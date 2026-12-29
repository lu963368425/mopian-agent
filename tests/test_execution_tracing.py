"""隔离临时库、模型和接收端。仅启动本项目的 HTTP 入口。"""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace.export import SpanExportResult
from PIL import Image

from app.application.harness import Harness, execution
from app.application.harness.assertions import check_goal, check_result
from app.application.harness.budget import BudgetExceeded
from app.application.harness.meter import BEIJING, RateCard, usage_of
from app.application.harness.trace import stage, trace_id
from app.domain.design.models import StudioError
from app.domain.execution import Limits, ModelCall
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.observability.tracing import OtlpSink, Telemetry, TraceConfig
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app

CHAT = "https://api.deepseek.com/chat/completions"
IMAGE = "https://open.bigmodel.cn/api/paas/v4/images/generations"
NONPUBLIC = "not-for-tracing"


def rows(root):
    return [json.loads(line) for line in (root / "traces/spans.jsonl").read_text().splitlines()]


def test_run_across_api_agent_tools_and_render(tmp_path):
    cfg = Settings(
        data=tmp_path,
        chat_url=CHAT,
        chat_model="deepseek-flash",
        chat_key="fake-private",
        native_tools=True,
        vector_search=False,
        aesthetic_model=False,
        tracing=TraceConfig(local=True),
    )

    def respond(req):
        assert req.url.host == "api.deepseek.com"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "id": "t",
                                    "function": {"name": "create_product_set", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "prompt_cache_hit_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 210,
                },
            },
        )

    upload = io.BytesIO()
    fixture = Image.new("RGBA", (400, 510))
    fixture.paste("#118877", (58, 40, 342, 470))
    fixture.save(upload, format="PNG")
    app = create_app(
        cfg, vision=LocalVision(None), provider=ModelProvider(cfg, httpx.MockTransport(respond))
    )
    with TestClient(app) as api:
        res = api.post(
            "/api/runs",
            data={"message": NONPUBLIC + " 制作商品套图", "search": "false"},
            files={"image": ("private-file.png", upload.getvalue(), "image/png")},
        )
        assert res.status_code == 202, res.text
        key = res.headers["x-trace-id"]
        thread = res.json()["id"]
        run = res.json()["turns"][0]["run"]
        assert api.get(f"/api/runs/{run['id']}/events").status_code == 200
        turn = api.get("/api/threads/" + thread).json()["turns"][0]
        assert turn["run"]["state"] == "done", turn["run"]["events"][-1]
        audit = turn["run"]["execution"]
        assert audit == turn["job"]["plan"]["execution"]
        assert audit["trace_id"] == key and audit["confirmed_tokens"] == 210
        assert Decimal(audit["cost_cny"]) in (Decimal(".000284"), Decimal(".000142"))
        assert audit["calls"][0]["cached_tokens"] == 100 and not audit["unpriced"]
        assert "deepseek-flash" not in json.dumps(audit)
        bad = api.post("/api/runs", data={"message": " "})
        assert bad.status_code == 422 and bad.headers["x-trace-id"] != key
    spans = [r for r in rows(tmp_path) if r["trace_id"] == key]
    assert not any(
        x in str(spans)
        for x in (NONPUBLIC, "fake-private", "private-file.png", "base64", "api.deepseek.com")
    )
    names = {s["name"] for s in spans}
    assert {
        "http.POST /api/runs",
        "conversation.run",
        "mopian.agent",
        "agent.decide",
        "model.chat",
        "tool.inspect_product",
        "tool.create_product_set",
        "render.execute",
        "workflow.render",
        "design.compose_candidates",
        "design.evaluate_layout",
    } <= names
    indexed = {s["span_id"]: s for s in spans}
    assert [s["name"] for s in spans if not s["parent_id"]] == ["http.POST /api/runs"]
    assert all(s["parent_id"] in indexed for s in spans if s["parent_id"])
    child = next(s for s in spans if s["name"] == "render.execute")
    assert indexed[child["parent_id"]]["name"] == "tool.create_product_set"
    assert any(s["status"] == "ERROR" for s in rows(tmp_path) if s["trace_id"] != key)


@pytest.mark.parametrize("response", [302, 401, 503])
def test_export_never_redirects_or_reveals_error(response, caplog):
    calls = []

    def sink(req):
        calls.append(req)
        return httpx.Response(
            response, headers={"location": "https://another.invalid/"}, text=NONPUBLIC
        )

    exporter = OtlpSink("https://receiver.invalid/v1/traces", {}, httpx.MockTransport(sink))
    assert exporter.export([]) == SpanExportResult.FAILURE
    assert len(calls) == 1 and NONPUBLIC not in caplog.text


def test_otlp_langfuse_sanitized_payload_and_flush(tmp_path, monkeypatch):
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "user.prompt=" + NONPUBLIC)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-secret=" + NONPUBLIC)
    cfg = Settings(
        data=tmp_path,
        tracing=TraceConfig(True, "langfuse", "https://lf.invalid", "sk-test", "proj"),
    )
    requests = []

    def sink(req):
        requests.append(req)
        return httpx.Response(200, content=b"")

    app = Telemetry(cfg, httpx.MockTransport(sink))

    def ok(req):
        return httpx.Response(200, json={"data": [{"url": NONPUBLIC}]})

    adapter = ModelProvider(cfg, httpx.MockTransport(ok))
    try:
        with app.bind(), stage("root", root=True), execution(cfg) as run:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(
                    copy_context().run,
                    adapter.request,
                    IMAGE,
                    "test",
                    {"model": "glm-image", "prompt": NONPUBLIC},
                    "背景模型",
                ).result()
                assert not pool.submit(trace_id).result()
            with pytest.raises(ValueError), stage("fail"):
                raise ValueError(NONPUBLIC)
            audit = run.audit()
            assert audit.cost_cny == "0.10" and audit.confirmed_tokens == 0
    finally:
        app.close()
    assert not trace_id()
    assert requests and not any("x-secret" in req.headers for req in requests)
    spans = []
    for req in requests:
        assert req.url.path == "/api/public/otel/v1/traces"
        assert (
            req.headers["authorization"] == "Bearer sk-test"
            and req.headers["langfuse-project-id"] == "proj"
        )
        assert NONPUBLIC.encode() not in req.content
        msg = ExportTraceServiceRequest.FromString(req.content)
        spans.extend(
            s for res in msg.resource_spans for scope in res.scope_spans for s in scope.spans
        )
    assert {s.trace_id.hex() for s in spans} == {audit.trace_id}
    assert {s.name for s in spans} == {"root", "fail", "model.image"}
    failure = next(s for s in spans if s.name == "fail")
    assert failure.status.code == 2 and not failure.events
    assert "0.10" in str(spans)
    assert NONPUBLIC not in str(rows(tmp_path))


@pytest.mark.parametrize(
    "mode,url",
    [
        ("langfuse", "http://remote.invalid"),
        ("langfuse", "https://user:bad@host"),
        ("langfuse", "https://invalid/path"),
        ("otlp", "http://host/v1/traces"),
        ("otlp", "https://host/v1/traces?secret=1"),
        ("invalid", "https://host"),
    ],
)
def test_export_config_fail_closed(mode, url):
    with pytest.raises(StudioError):
        TraceConfig(True, mode, url, "dummy", "project").destination()


def test_off_by_default_and_explicit_credentials(monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "other-project")
    assert TraceConfig().destination() is None
    with pytest.raises(StudioError):
        TraceConfig(mode="langfuse", url="https://example.org").destination()
    cfg = TraceConfig(mode="langfuse", url="http://localhost:3000", public="a", secret="b")
    assert cfg.destination()[1]["authorization"] == "Basic YTpi"
    cfg = TraceConfig(mode="otlp", url="http://127.0.0.1:4318/v1/traces", secret="private")
    assert "authorization" not in cfg.destination()[1] and "private" not in repr(cfg)


def test_deadline_circuit_and_timeout(tmp_path):
    cfg = Settings(data=tmp_path, limits=Limits(failure_limit=1))
    calls = []

    def fail(req):
        calls.append(req)
        raise httpx.ReadTimeout(NONPUBLIC)

    gateway = ModelProvider(cfg, httpx.MockTransport(fail))
    with execution(cfg) as run:
        with pytest.raises(StudioError, match="超时"):
            gateway.request(IMAGE, "abc", {"model": "glm-image", "prompt": NONPUBLIC}, "背景模型")
        with pytest.raises(BudgetExceeded, match="连续失败"):
            gateway.request(IMAGE, "abc", {"model": "glm-image", "prompt": NONPUBLIC}, "背景模型")
        run.budget.deadline = 0
        with pytest.raises(BudgetExceeded, match="时长"):
            gateway.request(CHAT, "abc", {"messages": []}, "对话模型")
        audit = run.audit()
        assert len(calls) == audit.requests == audit.images == audit.failures == audit.unpriced == 1
        assert audit.calls[0].error == "timeout" and audit.cost_cny is None
        assert NONPUBLIC not in audit.model_dump_json()
    assert not Harness(cfg).budget.streaks


def test_unknown_and_partial_costs():
    cfg = Settings()

    def respond(req):
        if req.url.host == "custom.invalid":
            return httpx.Response(429, json={})
        return httpx.Response(200, json={"usage": {"total_tokens": 45}})

    gateway = ModelProvider(cfg, httpx.MockTransport(respond))
    with execution(cfg) as run:
        gateway.request(IMAGE, "abc", {"model": "glm-image", "prompt": "example"}, "背景模型")
        gateway.request(CHAT, "abc", {"model": "deepseek-flash", "messages": []}, "对话模型")
        with pytest.raises(StudioError):
            gateway.request("https://custom.invalid", "abc", {"messages": []}, "图文模型")
        audit = run.audit()
        assert audit.unpriced == 2 and audit.cost_cny == "0.10"
        assert (
            audit.calls[-1].http_status == 429
            and audit.confirmed_tokens == 90
            and audit.estimated > 0
        )


def test_rates_and_bad_usage():
    rates = RateCard(
        {
            "holidays": ["2026-01-01"],
            "rates": [
                {
                    "host": "example",
                    "model": "m",
                    "input_million": "2",
                    "cached_million": "0.5",
                    "output_million": "3",
                    "offpeak_multiplier": "0.5",
                }
            ],
        }
    )
    clean = usage_of(
        {"input_tokens": 10, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 6}}
    )
    assert clean["cached_tokens"] == 6 and clean["total_tokens"] == 14
    for day, expected in ((1, ".0000115"), (2, ".000023"), (3, ".0000115")):
        call = ModelCall(operation="chat", elapsed_ms=1, **clean)
        rates.quote("example", "m", call, datetime(2026, 1, day, 10, tzinfo=BEIJING))
        assert Decimal(call.cost_cny) == Decimal(expected)
    assert usage_of({"input_tokens": True, "total_tokens": -1})["total_tokens"] is None
    assert not usage_of({"input_tokens": 9, "output_tokens": 1, "total_tokens": 4})


def test_goal_and_schema_guards():
    run = Harness(Settings())
    with pytest.raises(StudioError):
        check_goal(run, SimpleNamespace(read_only=True), "create_product_set")
    for data in (
        {"状态": "完成", "张数": 1},
        {"状态": "完成", "张数": 4, "原文": "data:image/png;base64,xx"},
    ):
        with pytest.raises(StudioError):
            check_result(run, "create_product_set", data)
    assert run.audit().guards == ["goal_drift", "result_contract", "result_contract"]


def test_unknown_rate_free_flash_and_budget_denial(tmp_path):
    cfg = Settings(data=tmp_path, tracing=TraceConfig(local=True), limits=Limits(requests=2))
    observer = Telemetry(cfg)

    def reply(request):
        return httpx.Response(200, json={"usage": {"prompt_tokens": 16, "completion_tokens": 19}})

    provider = ModelProvider(cfg, httpx.MockTransport(reply))
    try:
        with observer.bind(), stage("root"), execution(cfg) as run:
            provider.request(IMAGE, "", {"messages": [], "model": "glm-4.6v-flash"}, "参考图分析")
            provider.request(
                "https://other.invalid",
                "",
                {"messages": [], "model": "glm-4.6v-flash"},
                "参考图分析",
            )
            with pytest.raises(BudgetExceeded):
                provider.request(CHAT, "", {"messages": [], "model": "deepseek-flash"}, "对话模型")
            audit = run.audit()
            assert audit.confirmed_tokens == 70
            assert audit.cost_cny == "0" and audit.unpriced == 1 and len(audit.calls) == 2
    finally:
        observer.close()
    data = rows(tmp_path)
    assert (
        len([s for s in data if s["attributes"].get("langfuse.observation.type") == "generation"])
        == 2
    )
    assert (
        next(s for s in data if s["name"] == "model.chat")["attributes"]["error.type"] == "budget"
    )


def test_failure_isolation_and_html_report(tmp_path, monkeypatch, caplog):
    from app.application.harness import meter
    from scripts.trace_report import load_trace, report

    def unavailable(req):
        raise httpx.ConnectError(NONPUBLIC)

    cfg = Settings(
        data=tmp_path, tracing=TraceConfig(True, "otlp", "http://localhost:4318/v1/traces")
    )
    observer = Telemetry(cfg, httpx.MockTransport(unavailable))
    monkeypatch.setattr(meter.prices, "usd_cny", Decimal(5))

    def ok(req):
        return httpx.Response(200, json={"data": [{"b64_json": "example"}]})

    try:
        with observer.bind(), stage("root", root=True), execution(cfg) as run:
            provider = ModelProvider(cfg, httpx.MockTransport(ok))
            provider.request(IMAGE, "", {"model": "glm-image", "prompt": NONPUBLIC}, "背景模型")
            audit = run.audit()
    finally:
        observer.close()
    rows = load_trace(tmp_path / "traces", audit.trace_id)
    assert "追踪接收端不可用" in caplog.text and NONPUBLIC not in caplog.text
    a = rows[-1]["attributes"]
    assert json.loads(a["langfuse.observation.cost_details"])["total"] == 0.02
    a["unsafe"] = "<script>alert(1)</script>"
    html = report(rows, True)
    assert "<script>" not in html and NONPUBLIC not in html
    assert "模拟模型" in html and "¥0.10" in html
    with pytest.raises(ValueError):
        load_trace(tmp_path / "traces", "../test")


def test_model_rejection_does_not_charge_zero_or_repeat_invalid_calls(tmp_path):
    cfg = Settings(data=tmp_path, limits=Limits(failure_limit=1))

    def rejected(req):
        return httpx.Response(200, json={"error": {"message": NONPUBLIC}})

    provider = ModelProvider(cfg, httpx.MockTransport(rejected))
    with execution(cfg) as run:
        with pytest.raises(StudioError):
            provider.request(IMAGE, "", {"model": "glm-image", "prompt": "x"}, "背景模型")
        with pytest.raises(BudgetExceeded):
            provider.request(IMAGE, "", {"model": "glm-image", "prompt": "x"}, "背景模型")
        assert run.audit().failures == run.audit().unpriced == 1
        assert NONPUBLIC not in run.audit().model_dump_json()
        assert run.audit().cost_cny is None
        for count in (0, -1, False):
            with pytest.raises(StudioError, match="张数"):
                provider.request(IMAGE, "", {"n": count, "prompt": "x"}, "背景模型")
        assert run.audit().requests == 1
