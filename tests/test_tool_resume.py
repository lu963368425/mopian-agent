"""强制跨进程退出，外部调用由计数替身接管。"""

import base64
import io
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from app.application.harness import execution
from app.composition import Studio
from app.domain.design.models import StudioError
from app.domain.retrieval.visual import Asset, Hit
from app.infrastructure.config import ASSETS, QueueConfig, Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.queue.checkpoints import Checkpoints
from app.infrastructure.queue.task_state import attempt
from app.launch import halt, redis_binary, start_redis
from app.worker import Worker, run_attempt


@pytest.fixture
def cfg():
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        yield Settings(
            data=Path(root),
            vector_search=True,
            semantic_search=False,
            aesthetic_model=False,
            queue=QueueConfig(backend="redis", lease=6, attempts=5, timeout=120),
            image_url="https://example.org/v1/images/generations",
            image_model="glm-image",
            image_key="private-test-key",
        )


@pytest.fixture
def running(cfg):
    if not redis_binary() or not os.getenv("MOPIAN_TEST_REDIS"):
        pytest.skip("需要真实本地 Redis")
    server = start_redis(cfg)
    try:
        time.sleep(0.5)
        yield
    finally:
        halt(server)


def submit(studio):
    route = studio.registry.combine("local", "image", "local")
    with Image.open(ASSETS / "headphones.png") as im:
        return studio.tasks.enqueue(
            route, im.convert("RGBA"), {}, text="给这款头戴式耳机制作商品套图"
        )


def mock_calls(cfg, key, token, parent, sender):
    from app.application.retrieval.library import VisualLibrary
    from app.application.retrieval.research import ReferenceSearch
    from app.application.tools.design_tools import DesignTools
    from app.infrastructure.vision.local import LocalVision

    def record(name):
        with (cfg.data / "counts").open("a") as f:
            print(name, file=f, flush=True)

    def search(_, space, *args, **kwargs):
        record(space)
        buf = io.BytesIO()
        with Image.open(ASSETS / "headphones.png") as img:
            img.thumbnail((240, 240))
            img.convert("RGB").save(buf, "JPEG")
        return [Hit(Asset(space, space, "product", "耳机", "耳机"), 0.92, buf.getvalue(), "mock")]

    def send(*_):
        record("paid-model")
        return {
            "data": [
                {"b64_json": base64.b64encode((ASSETS / "daylight.png").read_bytes()).decode()}
            ]
        }

    def counted(cls, name):
        method = getattr(cls, name)

        def call(*args, **kwargs):
            record(name)
            return method(*args, **kwargs)

        setattr(cls, name, call)

    counted(LocalVision, "analyze")
    counted(ReferenceSearch, "analyze")
    counted(DesignTools, "direct")
    counted(DesignTools, "compose")
    VisualLibrary.search = search
    ModelProvider._send = send
    raw = Checkpoints.save
    receipt = Checkpoints.complete_call

    def interrupt_once(name):
        marker = cfg.data / name
        if not marker.exists():
            marker.touch()
            os._exit(42)

    def save(cp, run, slot, step, state, *args, **kwargs):
        raw(cp, run, slot, step, state, *args, **kwargs)
        if step == "检索商品主体库":
            interrupt_once("after-subject")
        if slot == "design" and len([x for x in state["done"] if x[0].startswith("compose")]) == 1:
            interrupt_once("after-compose")

    def complete(cp, *args):
        receipt(cp, *args)
        interrupt_once("after-image-response")

    Checkpoints.save = save
    Checkpoints.complete_call = complete
    run_attempt(cfg, key, token, parent, sender)


def test_interrupt_three_times_and_resume(cfg, running):
    studio = Studio(cfg)
    key, thread = submit(studio)
    worker = Worker(cfg, target=mock_calls)
    worker.bus.setup()
    for n in range(4):
        worker.repair()
        assert worker.step(100)
        row = worker.ledger.result(key)
        turn = studio.chat.log.read(thread)[0]
        print(
            n,
            dict(row),
            turn["answer"],
            (cfg.data / "counts").read_text() if (cfg.data / "counts").exists() else "",
        )
        assert row["state"] == ("done" if n == 3 else "retry")
        with studio.store.session() as db:
            db.execute("UPDATE queue_tasks SET ready=0 WHERE id=?", (key,))
    counts = (cfg.data / "counts").read_text().splitlines()
    assert counts.count("subject") == counts.count("design") == counts.count("paid-model") == 1
    assert (
        counts.count("direct") == 1
        and counts.count("compose") == 4
        and counts.count("analyze") == 2
    )
    assert turn["job"]["state"] == "done"
    assert turn["run"]["execution"]["images"] == 1
    assert turn["run"]["execution"]["requests"] == 1
    audit = turn["run"]["execution"]
    assert audit["agents"]["visual"]["images"] == 1
    assert audit["calls"][0]["agent"] == "visual"
    assert sum(row["steps"] for row in audit["agents"].values()) == len(audit["delegations"])
    assert all(row["steps"] for row in audit["agents"].values())
    for action in (
        "search_subjects",
        "search_designs",
        "direct_shots",
        "generate_plate",
        "check_delivery",
    ):
        assert sum(e["tool"] == action for e in audit["delegations"]) == 1
    assert len(list((studio.store.root / key).glob("*-small.jpg"))) == 4
    with studio.store.session() as db:
        for table in ("queue_checkpoints", "queue_artifacts", "queue_calls", "queue_inputs"):
            assert db.execute("SELECT count(*) FROM " + table).fetchone()[0] == 0


def test_pending_call_and_stale_owner(cfg):
    studio = Studio(cfg)
    key, _ = submit(studio)
    ledger = Worker(cfg).ledger
    token = ledger.claim(key)
    with attempt(studio.store, key, token), execution(cfg) as run:
        cp = run.checkpoints
        cp.begin_call(cfg.image_url, {"model": "sample"}, "image")
        with pytest.raises(StudioError):
            Checkpoints(studio.store, key).begin_call(cfg.image_url, {"model": "sample"}, "image")
        ledger.settle(key, token)
        assert ledger.result(key)["reason"] == "guarded_interrupted"
        with pytest.raises(RuntimeError):
            cp.save(run, "design", "过期", {})


def test_corrupt_artifact_stops_replay(cfg):
    studio = Studio(cfg)
    key, _ = submit(studio)
    ledger = Worker(cfg).ledger
    with attempt(studio.store, key, ledger.claim(key)), execution(cfg) as run:
        cp = run.checkpoints
        cp.save(run, "turn", "示例", {"image": b"binary"})
        with studio.store.session() as db:
            db.execute("UPDATE queue_artifacts SET body=x'00'")
        with pytest.raises(StudioError, match="断点校验失败"):
            cp.load(run, "turn")


def barrier(cfg, key, token, parent, sender):
    (cfg.data / key).touch()
    run_attempt(cfg, key, token, parent, sender)


def test_two_workers_same_stream(cfg, running):
    cfg = replace(cfg, vector_search=False)
    studio = Studio(cfg)
    keys = [
        studio.tasks.enqueue(
            studio.registry.combine("local", "local", "off"), None, {}, text="你好"
        )[0]
        for _ in range(2)
    ]
    workers = [Worker(cfg, target=barrier) for _ in range(2)]
    for worker in workers:
        worker.bus.setup()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(w.step) for w in workers]
        for _ in range(150):
            if all(
                w.ledger.result(k)["state"] == "running" for w, k in zip(workers, keys, strict=True)
            ):
                break
            time.sleep(0.02)
        else:
            pytest.fail("两个任务未并发运行")
        assert all(f.result() for f in results)
    for k in keys:
        final = workers[0].ledger.result(k)
        assert final["state"] == "done" and final["attempt"] == 1
    assert workers[0].bus.client.xlen(workers[0].bus.stream) == 0


def test_reuse_decision_and_original_budget(cfg, monkeypatch):
    studio = Studio(cfg)
    task, _ = submit(studio)
    ledger = Worker(cfg).ledger
    first = ledger.claim(task)
    calls = []
    payload = {"model": "example", "messages": [{"role": "user", "content": "private-input"}]}

    def decision(*_):
        calls.append(True)
        return {
            "choices": [{"message": {"content": "approved", "reasoning_content": "do-not-store"}}],
            "usage": {"total_tokens": 55},
        }

    monkeypatch.setattr(ModelProvider, "_send", decision)
    with attempt(studio.store, task, first), execution(cfg) as run:
        body = studio.provider.request(cfg.image_url, "private-test-key", payload, "对话模型")
        assert body["choices"][0]["message"]["content"] == "approved"
    with studio.store.session() as db:
        receipt = db.execute("SELECT receipt FROM queue_calls WHERE task=?", (task,)).fetchone()[0]
        assert all(
            term not in receipt for term in (b"do-not-store", b"private-input", b"private-test-key")
        )
        db.execute("UPDATE queue_tasks SET lease=0 WHERE id=?", (task,))
    second = ledger.claim(task)
    with attempt(studio.store, task, second), execution(cfg) as run:
        restored = studio.provider.request(cfg.image_url, "private-test-key", payload, "对话模型")
        assert restored["choices"][0]["message"]["content"] == "approved"
        assert len(calls) == run.audit().requests == 1 and run.audit().confirmed_tokens == 55
        with pytest.raises(StudioError, match="阻止重复"):
            Checkpoints(studio.store, task).begin_call(
                cfg.image_url, {"model": "different"}, "对话模型"
            )


def test_market_checkpoint_round_trip(cfg, monkeypatch):
    from types import SimpleNamespace

    from app.application.retrieval.research import Candidates, ReferenceSearch
    from app.domain.retrieval.references import PlatformReport, Product, Study
    from app.infrastructure.queue.task_state import guard_external
    from app.infrastructure.vector.candidate_match import Match

    studio = Studio(cfg)
    task, _ = submit(studio)
    ledger = Worker(cfg).ledger
    service = ReferenceSearch(None, markets=object())
    image = Image.new("RGB", (280, 280), "blue")
    plan = SimpleNamespace(profile=None)
    product = Product("store", "cup", "https://example.org/1", "", ("photo",))
    folder = cfg.data / "gallery"
    folder.mkdir()
    calls = []

    def retrieve(*_, **kwargs):
        calls.append("retrieve")
        guard_external()
        return Candidates(
            "水杯",
            1,
            [(product, "photo", "主图")],
            reports=[PlatformReport(platform="京东", status="ready")],
            market=True,
            pictures={"photo": image},
            matches={"photo": Match(0.9, 0.8)},
        )

    def analyze(batch, *_):
        if "analyze" not in calls:
            calls.append("analyze")
            raise InterruptedError
        assert batch.gallery[0][0] == product and batch.matches["photo"].cosine == 0.9
        assert batch.pictures["photo"].tobytes() == image.tobytes()
        return Study(status="ready")

    monkeypatch.setattr(service, "retrieve", retrieve)
    monkeypatch.setattr(service, "analyze", analyze)
    with (
        attempt(studio.store, task, ledger.claim(task)),
        execution(cfg),
        pytest.raises(InterruptedError),
    ):
        service.run(plan, None, folder, lambda *_: None)
    with studio.store.session() as db:
        db.execute("UPDATE queue_tasks SET lease=0 WHERE id=?", (task,))
    token = ledger.claim(task)
    assert token
    with attempt(studio.store, task, token), execution(cfg):
        assert service.run(plan, None, folder, lambda *_: None).status == "ready"
    assert calls == ["retrieve", "analyze"]


def fail_revision(cfg, key, token, parent, sender):
    save = Checkpoints.save

    def interrupt(cp, run, slot, step, state, *args, **kwargs):
        save(cp, run, slot, step, state, *args, **kwargs)
        if slot == "revision" and state[-1] == 1:
            os._exit(12)

    Checkpoints.save = interrupt
    run_attempt(cfg, key, token, parent, sender)


def test_resume_revision_never_overwrites_original(cfg, running):
    studio = Studio(cfg)
    worker = Worker(cfg)
    worker.bus.setup()
    route = studio.registry.combine("local", "local", "off")
    with Image.open(ASSETS / "headphones.png") as im:
        old, thread = studio.tasks.enqueue(route, im.convert("RGBA"), {}, text="制作商品套图")
    assert worker.step()
    original = (studio.store.root / old / "scene.jpg").read_bytes()
    job, _ = studio.tasks.enqueue(route, None, {}, text="把海报标题改为「安静日常」", thread=thread)
    worker.target = fail_revision
    assert worker.step()
    assert worker.ledger.result(job)["state"] == "retry"
    with studio.store.session() as db:
        db.execute("UPDATE queue_tasks SET ready=0 WHERE id=?", (job,))
    worker.repair()
    assert worker.step()
    assert worker.ledger.result(job)["state"] == "done"
    assert (studio.store.root / old / "scene.jpg").read_bytes() == original
    assert (studio.store.root / job / "scene.jpg").read_bytes() != original
    assert not list(studio.store.root.glob(".stage-*"))


def test_role_decision_reused_if_interrupted_before_business_step(cfg, monkeypatch):
    """The decision is durable even if its consuming business action has no snapshot yet."""
    cfg = replace(
        cfg,
        agent_decisions=5,
        native_tools=True,
        chat_url="https://mock.invalid/chat",
        chat_key="private-test-key",
        chat_model="chat",
    )
    studio = Studio(cfg)
    task, _ = submit(studio)
    ledger = Worker(cfg).ledger
    calls = []

    def decide(*args):
        calls.append(args[-1])
        fn = {"name": "inspect_product", "arguments": '{"variant":"detailed","shot":""}'}
        msg = {"tool_calls": [{"type": "function", "function": fn}]}
        return {"choices": [{"message": msg}], "usage": {"total_tokens": 36}}

    def interrupted():
        raise OSError("interrupted before snapshot")

    def perform(run, operation):
        run.supervisor.provider = studio.provider
        return run.supervisor.dispatch(
            ("inspect_product", ""), operation, probe=lambda goal: {"small": False}
        )

    monkeypatch.setattr(ModelProvider, "_send", decide)
    with attempt(studio.store, task, ledger.claim(task)), execution(cfg) as run:
        with pytest.raises(OSError, match="interrupted before snapshot"):
            perform(run, interrupted)
        assert len(calls) == 1 and run.audit().requests == 1
    with studio.store.session() as db:
        db.execute("UPDATE queue_tasks SET lease=0 WHERE id=?", (task,))
    with attempt(studio.store, task, ledger.claim(task)), execution(cfg) as run:
        assert perform(run, lambda: "recovered") == "recovered"
        audit = run.audit()
        assert audit.delegations[0].variant == "detailed"
        assert audit.delegations[0].policy == "model"
        assert audit.agents["product"].requests == audit.requests == 1 and audit.tokens == 36
    assert calls == ["子 Agent 决策"]
