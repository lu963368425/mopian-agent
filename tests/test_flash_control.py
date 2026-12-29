"""隔离智谱调用、限流与文案解析。只使用本地 HTTP 假响应、临时目录。"""

import multiprocessing
import time

import httpx
import pytest
from PIL import Image

from app.application.harness import execution
from app.application.harness.budget import Budget
from app.domain.design.models import CopyFormatError, ModelHTTPError, StudioError
from app.domain.execution import Limits, ModelCall
from app.infrastructure.config import Settings
from app.infrastructure.llm.flash_gate import flash_slot
from app.infrastructure.llm.provider import ModelProvider

URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
PAYLOAD = {"model": "glm-4.6v-flash", "messages": []}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"error": {"code": "1305"}}, "1305"),
        ({"error": {"code": 1302}}, "1302"),
        ({"code": "1308"}, "1308"),
        ({"error": {"code": "９９９９"}}, ""),
        ({"error": {"code": "not-public"}}, ""),
        ({"error": {"code": "1113"}, "padding": "a" * 16500}, ""),
    ],
)
def test_sanitized_receipt(tmp_path, body, expected):
    def respond(req):
        return httpx.Response(
            429, headers={"Retry-After": "25"}, json={**body, "message": "not-public"}
        )

    cfg = Settings(data=tmp_path)
    with execution(cfg) as run, pytest.raises(ModelHTTPError):
        ModelProvider(cfg, httpx.MockTransport(respond)).request(
            URL, "private-key", PAYLOAD, "商品文案创作"
        )
    audit = run.audit()
    assert audit.requests == 1 and audit.calls[0].business_code == expected
    assert audit.calls[0].retry_after_seconds == 25 and audit.calls[0].http_status == 429
    assert (
        "not-public" not in audit.model_dump_json() and "private-key" not in audit.model_dump_json()
    )
    assert ModelCall(operation="copywriting", elapsed_ms=3).business_code == ""


def test_cooldown_no_replay_or_budget_loss(tmp_path, monkeypatch):
    cfg = Settings(data=tmp_path)
    gateway = ModelProvider(cfg)
    sent = []

    def throttle(*args):
        sent.append(True)
        raise ModelHTTPError("busy", 429, "1302", 120)

    monkeypatch.setattr(gateway, "_send", throttle)
    with execution(cfg) as run:
        with pytest.raises(ModelHTTPError):
            gateway.request(URL, "", PAYLOAD, "商品文案创作")
        with pytest.raises(StudioError, match="冷却期"):
            ModelProvider(cfg).request(URL, "", PAYLOAD, "商品文案创作")
        assert len(sent) == run.audit().requests == 1
        monkeypatch.setattr(gateway, "_send", lambda *args: {"ok": True})
        assert gateway.request(URL, "", dict(PAYLOAD, model="another-model"), "商品文案创作")["ok"]


def _enter(path, events):
    with flash_slot(path, Budget(Limits(seconds=12))):
        events.put(("start", time.monotonic()))
        time.sleep(0.15)
        events.put(("end", time.monotonic()))


def test_workers_share_slot(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    events = ctx.Queue()
    workers = [ctx.Process(target=_enter, args=(tmp_path, events)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=18)
        assert worker.exitcode == 0
    seen = sorted((events.get(timeout=2) for _ in range(4)), key=lambda v: v[1])
    assert [e[0] for e in seen] == ["start", "end", "start", "end"]
    assert seen[2][1] - seen[0][1] >= 1.98


def test_invalid_draft_distinct_from_transport(tmp_path):
    cfg = Settings(
        data=tmp_path, copy_vision=True, reference_model=PAYLOAD["model"], reference_url=URL
    )
    gateway = ModelProvider(
        cfg,
        httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "usage": {"total_tokens": 100},
                    "choices": [{"message": {"content": "not-json"}}],
                },
            )
        ),
    )
    with execution(cfg) as run, pytest.raises(CopyFormatError):
        gateway.write_ads(Image.new("RGB", (16, 16)), {})
    call = run.audit().calls[0]
    assert not call.error and not call.http_status and call.total_tokens == 100
