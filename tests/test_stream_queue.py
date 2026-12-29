"""Redis 用例使用临时数据目录和私有 socket，绝不连接本机工作室。"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from redis import RedisError

from app.composition import Studio
from app.domain.design.models import StudioError
from app.domain.session.chat import ThreadBusy
from app.infrastructure.config import ASSETS, QueueConfig, Settings
from app.infrastructure.observability.tracing import TraceConfig
from app.infrastructure.queue.streams import GROUP, Streams
from app.infrastructure.queue.task_state import attempt, guard_external
from app.launch import halt, redis_binary, start_redis
from app.presentation.server import create_app
from app.worker import Worker

LOCAL = {"chat_model_id": "local", "image_model_id": "local", "search_mode": "off"}


@pytest.fixture
def cfg():
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        yield Settings(
            data=Path(d),
            queue=QueueConfig(backend="redis", lease=3, timeout=120),
            shopping=False,
            vector_search=False,
            aesthetic_model=False,
        )


def start(cfg):
    proc = start_redis(cfg)
    bus = Streams(cfg)
    for _ in range(60):
        try:
            bus.setup()
            bus.client.close()
            return proc
        except RedisError:
            time.sleep(0.05)
    halt(proc)
    pytest.fail("临时 Redis 未启动")


@pytest.fixture
def server(cfg):
    if not redis_binary() or not os.getenv("MOPIAN_TEST_REDIS"):
        pytest.skip("设置 MOPIAN_TEST_REDIS=1 后验证真实 Redis")
    processes = [start(cfg)]
    try:
        yield processes
    finally:
        for proc in processes:
            halt(proc)


def submit(studio, thread=""):
    return studio.tasks.enqueue(
        studio.registry.combine("local", "local", "off"),
        None,
        {},
        text="你好，私有提示",
        thread=thread,
        search=False,
    )


def expire(worker, key):
    with worker.ledger.store.session() as db:
        db.execute("UPDATE queue_tasks SET lease=0,ready=0 WHERE id=?", (key,))


def test_outbox_guards_and_fencing(cfg):
    studio = Studio(cfg)
    key, thread = submit(studio)
    with pytest.raises(ThreadBusy):
        submit(studio, thread)
    worker = Worker(cfg)
    ledger = worker.ledger
    assert ledger.due() == [key]
    first = ledger.claim(key)
    assert not ledger.claim(key)
    expire(worker, key)
    second = ledger.claim(key)
    assert second and first != second
    assert not ledger.renew(key, first)
    with attempt(studio.store, key, first), pytest.raises(RuntimeError):
        studio.chat.log.complete(1, None, None)
    with attempt(studio.store, key, second):
        guard_external()
    expire(worker, key)
    assert ledger.claim(key) is None
    assert ledger.result(key)["reason"] == "guarded_interrupted"
    assert "重复扣费" in studio.chat.log.read(thread)[0]["answer"]
    assert not ledger.due()


def test_retry_schedule_and_completed_before_ack(cfg):
    studio = Studio(cfg)
    key, _ = submit(studio)
    ledger = Worker(cfg).ledger
    token = ledger.claim(key)
    ledger.settle(key, token)
    assert ledger.result(key)["state"] == "retry"
    assert not ledger.claim(key) and not ledger.due()
    expire(Worker(cfg), key)
    token = ledger.claim(key)
    studio.store.create(key)
    studio.store.update(key, "done", 100, "完成")
    expire(Worker(cfg), key)
    assert not ledger.claim(key)
    assert ledger.result(key)["state"] == "done"
    assert studio.chat.log.journal.read(key)["state"] == "done"
    assert not ledger.renew(key, token)


def test_capacity_and_atomicity(cfg):
    studio = Studio(replace(cfg, queue=cfg.queue.model_copy(update={"capacity": 1})))
    submit(studio)
    with pytest.raises(StudioError, match="队列已满"):
        submit(studio)
    with studio.store.session() as db:
        assert db.execute("SELECT count(*) FROM turns").fetchone()[0] == 1


def test_real_pipeline_across_restart(cfg, server, monkeypatch):
    cfg = replace(cfg, tracing=TraceConfig(local=True))
    monkeypatch.setattr(Studio, "prepare_demo", lambda _: None)
    worker = Worker(cfg)
    bus = worker.bus
    f = {"image": ("photo.png", (ASSETS / "headphones.png").read_bytes(), "image/png")}
    with TestClient(create_app(cfg)) as client:
        resp = client.post(
            "/api/runs", data={**LOCAL, "message": "给这款头戴式耳机做一套商品图"}, files=f
        )
        assert resp.status_code == 202, resp.text
        trace_id = resp.headers["X-Trace-Id"]
        thread = resp.json()["id"]
        key = resp.json()["turns"][0]["run"]["id"]
        assert client.delete("/api/threads/" + thread).status_code == 409
        assert bus.publish(key) == bus.publish(key)
        assert [v for _, v in bus.client.xrange(bus.stream)] == [{"id": key}]
        assert client.get("/api/queue").json()["counts"] == {"queued": 1}
    halt(server[0])
    server.append(start(cfg))
    assert bus.client.xlen(bus.stream) == 1
    with TestClient(create_app(cfg)) as client:
        assert worker.step()
        turn = client.get("/api/threads/" + thread).json()["turns"][0]
        assert turn["run"]["state"] == "done", turn["answer"]
        assert turn["job"]["id"] == key and turn["job"]["state"] == "done"
        assert len(turn["job"]["plan"]["shots"]) == 4
        assert client.get(turn["preview_url"]).status_code == 200
        events = client.get(f"/api/runs/{key}/events?after=2").text
        assert "TOOL_CALL_RESULT" in events and "RUN_FINISHED" in events
        spans = [
            json.loads(line) for line in (cfg.data / "traces/spans.jsonl").read_text().splitlines()
        ]
        assert {"queue.execute", "conversation.run", "render.execute"} <= {
            s["name"] for s in spans if s["trace_id"] == trace_id
        }
        resp = client.post("/api/jobs", data={**LOCAL, "name": "头戴式耳机"}, files=f)
        assert resp.status_code == 202, resp.text
        assert worker.step()
        assert worker.ledger.result(resp.json()["id"])["state"] == "done"
        assert bus.client.xlen(bus.stream) == 0
        with worker.ledger.store.session() as db:
            assert db.execute("SELECT count(*) FROM queue_inputs").fetchone()[0] == 0
            assert (
                db.execute("SELECT count(*) FROM queue_tasks WHERE payload!='{}'").fetchone()[0]
                == 0
            )


def hang(*_):
    time.sleep(60)


def crash(*_):
    os._exit(7)


def test_abandoned_pending_timeout_and_dead_letter(cfg, server):
    studio = Studio(cfg)
    key, thread = submit(studio)
    abandoned = Worker(cfg)
    mid, _ = abandoned.bus.receive()
    first = abandoned.ledger.claim(key)
    assert first and abandoned.bus.client.xpending(abandoned.bus.stream, GROUP)["pending"] == 1
    time.sleep(3.15)
    cfg = replace(cfg, queue=cfg.queue.model_copy(update={"timeout": 1}))
    worker = Worker(cfg, target=hang)
    assert worker.step(100)
    assert worker.ledger.result(key)["reason"] == "timeout"
    assert worker.ledger.result(key)["state"] == "retry"
    expire(worker, key)
    worker.repair()
    worker.target = crash
    assert worker.step(100)
    assert worker.ledger.result(key)["state"] == "failed"
    assert worker.ledger.result(key)["attempt"] == 3
    assert worker.bus.client.xlen(worker.bus.dead) == 1
    assert worker.bus.client.xpending(worker.bus.stream, GROUP)["pending"] == 0
    assert "私有提示" not in json.dumps(
        worker.bus.client.xrange(worker.bus.dead), ensure_ascii=False
    )
    assert not worker.bus.ack(mid, key, "interrupted", 1)
    assert worker.bus.client.xlen(worker.bus.dead) == 1
    assert studio.chat.log.read(thread)[0]["run"]["state"] == "failed"


def test_outage_and_backoff_replay(cfg, server):
    studio = Studio(cfg)
    halt(server[0])
    key, _ = submit(studio)
    server.append(start(cfg))
    worker = Worker(cfg, target=crash)
    assert worker.step()
    assert worker.ledger.result(key)["state"] == "retry"
    expire(worker, key)
    worker = Worker(cfg)
    assert worker.step()
    assert worker.ledger.result(key)["state"] == "done"
    assert worker.ledger.result(key)["attempt"] == 2
    assert worker.bus.client.xlen(worker.bus.stream) == 0


def isolated_env(cfg):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STUDIO_")}
    env.update(
        PYTHON_DOTENV_DISABLED="1",
        STUDIO_DATA_DIR=str(cfg.data),
        STUDIO_QUEUE_BACKEND="redis",
        STUDIO_QUEUE_LEASE="3",
        STUDIO_REDIS_URL="",
        STUDIO_SHOPPING="0",
        STUDIO_TRACE_EXPORT="off",
        STUDIO_VECTOR_SEARCH="0",
        STUDIO_AESTHETIC_MODEL="0",
    )

    return env


def test_killed_worker_and_real_cli_takeover(cfg, server):
    studio = Studio(cfg)
    key, thread = submit(studio)
    ledger = Worker(cfg).ledger
    env = isolated_env(cfg)

    def wait_for(predicate):
        start_at = time.monotonic()
        while time.monotonic() - start_at < 25:
            if predicate():
                return
            time.sleep(0.04)
        pytest.fail("Worker 未在预期时间内完成接管")

    cmd = [sys.executable, "-m", "app.worker"]
    first = subprocess.Popen(cmd, env=env)
    try:
        wait_for(lambda: ledger.result(key)["state"] == "running")
        first.kill()
        first.wait(4)
    finally:
        halt(first)
    second = subprocess.Popen(cmd, env=env)
    try:
        wait_for(lambda: ledger.result(key)["state"] == "done")
        assert ledger.result(key)["attempt"] == 2
        assert len(studio.chat.log.read(thread)) == 1
        assert studio.tasks.stats()["workers"] == 1
        wait_for(lambda: studio.tasks.bus.client.xlen(studio.tasks.bus.stream) == 0)
    finally:
        halt(second)


def test_launcher_and_http(cfg):
    if not redis_binary() or not os.getenv("MOPIAN_TEST_REDIS"):
        pytest.skip("真实本地启动测试需要 MOPIAN_TEST_REDIS=1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    service = subprocess.Popen(
        [sys.executable, "-c", f"from app.launch import launch; launch({port})"],
        env=isolated_env(cfg),
    )
    bus = Streams(cfg)
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=40, trust_env=False
        ) as client:
            for _ in range(200):
                assert service.poll() is None
                try:
                    if client.get("/api/queue").json()["workers"] == cfg.queue.workers:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.25)
            else:
                pytest.fail("一键启动失败")
            resp = client.post("/api/chat", data={**LOCAL, "message": "你好"})
            assert resp.status_code == 200
            thread = resp.json()["id"]
            resp = client.post(
                "/api/runs", data={**LOCAL, "thread": thread, "message": "给我文案建议"}
            )
            assert resp.status_code == 202
            key = resp.json()["turns"][-1]["run"]["id"]
            assert "RUN_FINISHED" in client.get(f"/api/runs/{key}/events").text
            assert client.get("/api/queue").json()["counts"] == {"done": 2}
    finally:
        halt(service)
    with pytest.raises(RedisError):
        bus.client.ping()
