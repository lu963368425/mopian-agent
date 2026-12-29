"""在无凭据、无外网的条件下验证执行边界和设计依据。"""

import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from app.application.harness import Harness, active, execution
from app.application.harness.budget import BudgetExceeded
from app.application.prompts.registry import PromptRegistry, prompt
from app.application.retrieval.design_rag import ROOT, Knowledge, knowledge, vision_context
from app.application.tools.product_tools import NoInput, SearchInput
from app.domain.design.art import Frame
from app.domain.design.models import Copy, StudioError
from app.domain.execution import Limits
from app.infrastructure.composition.composition_grid import regions
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider


def test_prompt_contracts_are_versioned(tmp_path):
    data = Path("configs/prompts.toml").read_text()
    cfg = tmp_path / "p.toml"
    cfg.write_text(data.replace("$corner", "$key"))
    with pytest.raises(ValueError, match="参数不匹配"):
        PromptRegistry(cfg)
    with execution(Settings()) as run:
        with pytest.raises(ValueError):
            prompt("stage", base="x")
        assert "$secret" in prompt("concept", brief="$secret")
        assert "$secret" not in run.audit().model_dump_json()
        assert run.audit().prompts["concept"].startswith("v2-")


def test_repeat_and_terminal_guards():
    run = Harness(Settings())
    run.enter("search_subjects", NoInput())
    run.enter("analyze_references", NoInput())
    with pytest.raises(StudioError, match="相同"):
        run.enter("analyze_references", NoInput())
    run.enter("search_designs", NoInput())
    run.enter("analyze_references", NoInput())
    run.enter("create_product_set", NoInput())
    with pytest.raises(StudioError, match="结束"):
        run.enter("revise_product_set", NoInput())


def test_auto_source_guard_tracks_effective_target():
    run = Harness(Settings())
    run.enter("search_products", SearchInput(), sources=["jd", "brand"])
    with pytest.raises(StudioError, match="相同"):
        run.enter("search_products", SearchInput(source="jd"), sources=["jd", "brand"])
    run.enter("search_products", SearchInput(), sources=["brand"])


def test_ledger_boundaries_and_isolation():
    calls = []

    def reply(req):
        calls.append(json.loads(req.content))
        return httpx.Response(200, json={"usage": {"total_tokens": 157}})

    cfg = Settings(limits=Limits(requests=2, images=1, tokens=1000))
    gateway = ModelProvider(cfg, httpx.MockTransport(reply))

    def send(payload):
        gateway.request("https://mock.invalid/test", "key", payload, "测试")

    with ThreadPoolExecutor(max_workers=2) as pool, execution(cfg) as run:
        send({"messages": [{"content": "test"}]})
        assert 128 <= calls[0]["max_tokens"] < 1000
        assert run.audit().tokens == 157 and run.audit().estimated == 0
        pool.submit(copy_context().run, send, {"prompt": "test"}).result()
        with pytest.raises(BudgetExceeded):
            send({"messages": []})
        assert run.audit().requests == 2 and run.audit().images == 1
        assert pool.submit(active.get).result() is None
    assert not active.get()
    with execution(Settings(limits=Limits(images=0, tokens=0))) as other:
        for payload in ({"prompt": "a"}, {"input": {}, "parameters": {"n": 1}}, {"messages": []}):
            with pytest.raises(BudgetExceeded):
                send(payload)
        assert other.audit().requests == 0 and len(other.audit().blocked) == 2
    assert len(calls) == 2


def test_no_refund_on_failed_generation():
    cfg = Settings(limits=Limits(images=1))
    with execution(cfg) as run:
        with pytest.raises(TimeoutError), run.budget.reserve({"prompt": "test"}):
            raise TimeoutError
        assert run.audit().failures == 1
        with pytest.raises(BudgetExceeded), run.budget.reserve({"prompt": "test"}):
            pass


def test_concurrent_image_reservation():
    with execution(Settings(limits=Limits(images=1))) as run:

        def attempt():
            try:
                with run.budget.reserve({"prompt": "a"}):
                    return True
            except BudgetExceeded:
                return False

        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(attempt) for _ in range(16)]
            assert sum(j.result() for j in jobs) == 1
        assert run.audit().images == 1


def test_budget_settings_fail_closed(monkeypatch):
    monkeypatch.setenv("STUDIO_BUDGET_REQUESTS", "-4")
    with pytest.raises(StudioError, match="BUDGET"):
        Settings.load()


def test_flash_retries_share_budget(monkeypatch):
    monkeypatch.setattr("app.infrastructure.llm.art_provider.time.sleep", lambda n: None)
    attempts = []

    def busy(req):
        attempts.append(1)
        return httpx.Response(429, json={"error": {"code": "1302"}})

    cfg = Settings(
        reference_url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
        reference_key="not-a-key",
        reference_model="glm-4.6v-flash",
        limits=Limits(requests=1),
    )
    provider = ModelProvider(cfg, httpx.MockTransport(busy))
    with execution(cfg) as run, pytest.raises(BudgetExceeded):
        provider.plan_story(Image.new("RGB", (48, 48)))
    assert attempts == [1] and run.audit().failures == 1 and run.audit().estimated > 0


def test_contextual_grounding():
    kb = knowledge()
    plain = kb.retrieve("snack", 0.55, "多彩花生")
    pop = kb.retrieve("snack", 0.55, "多彩花生", "撞色漫画 大标题 my-secret")
    assert plain["scene"][0].id == "snack-warm"
    assert pop["scene"][0].id == "pop" and pop["scene"][1].id == "contrast"
    assert "my-secret" not in vision_context(pop)
    assert all(len(refs) == 2 for refs in pop.values()) and "white" not in pop
    assert kb.retrieve("snack", 0.56, "", "纸船")["scene"][1].id != "serve"
    assert kb.retrieve("snack", 0.56, "", "纸船", loose=True)["scene"][1].id == "serve"
    assert kb.retrieve("general", 2.5)["scene"][1].id == "wide"
    assert kb.retrieve("beauty", 0.5)["scene"][0].id == "beauty-sheen"


def test_malformed_card_rejected(tmp_path):
    raw = (ROOT / "composition.toml").read_text()
    (tmp_path / "recipe.toml").write_text(raw.replace("scale = 92", "scale = 105"))
    with pytest.raises(ValidationError):
        Knowledge(tmp_path)


def test_frame_is_constrained_and_changes_layout():
    f = knowledge().frame(knowledge().retrieve("general", 0.56)["scene"])
    for invalid in (
        {"scale": 100},
        {"lift": 7},
        {"split": "55"},
        {"typeface": "script"},
        {"extra": "command"},
    ):
        with pytest.raises(ValidationError):
            Frame.model_validate({**f.model_dump(), **invalid})
    subject = Image.new("RGBA", (570, 1000))
    state = []
    for scale, split, lift in [(70, 45, -6), (94, 65, 6)]:
        f.scale, f.split, f.lift = scale, split, lift
        region, title, sub, _ = regions(
            f, Copy(headline="花生", subtitle="看一看"), subject, inset=True, variant=0
        )
        assert min(region) >= 48 and max(region) <= 1552
        assert title[2] < region[0] and title[3] < sub[1] and sub[3] < 760
        state.append((region, title))
    assert state[0][0] != state[1][0] and state[0][1] != state[1][1]
