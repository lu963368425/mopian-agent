"""只读配置、分离的授权头和代理 DNS 限制。全程无外部调用。"""

import base64
import hashlib
import io
import json
import os
import socket
from dataclasses import replace

import httpx
import pytest
from PIL import Image

from app.domain.design.models import StudioError, Style
from app.infrastructure.config import Settings, with_globex
from app.infrastructure.llm.model_connection import destination
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "globex.env"
    path.write_text(
        "LLM_BASE_URL=https://api.deepseek.com/\n"
        "LLM_MODEL=deepseek-flash\nLLM_API_KEY=only-deepseek-test\nLLM_ENABLE_THINKING=0\n"
        "EMBEDDING_BASE_URL=https://open.bigmodel.cn/api/paas/v4/\n"
        "EMBEDDING_API_KEY=only-glm-test\nEMBEDDING_MODEL=embedding-3\n"
        "UNRELATED_GLOBEX_TEST=ignored\n"
    )
    return path


@pytest.mark.parametrize(
    ("enabled", "host", "model", "expected"),
    [
        (True, "open.bigmodel.cn", "glm-image", True),
        (False, "open.bigmodel.cn", "glm-image", False),
        (True, "other.invalid", "glm-image", False),
        (True, "open.bigmodel.cn", "another", False),
    ],
)
def test_official_background_request(monkeypatch, tmp_path, enabled, host, model, expected):
    monkeypatch.setattr("app.infrastructure.config.load_dotenv", lambda _: None)
    for name in list(os.environ):
        if name.startswith("STUDIO_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("STUDIO_GLM_WATERMARK_FREE", str(int(enabled)))
    monkeypatch.setenv("STUDIO_IMAGE_URL", f"https://{host}/api/paas/v4/images/generations")
    monkeypatch.setenv("STUDIO_IMAGE_MODEL", model)
    monkeypatch.setenv("STUDIO_IMAGE_KEY", "test-only-image")
    settings = replace(Settings.load(), data=tmp_path, catalog=None, default_id="auto")
    route = ModelRegistry(settings).combine("local", "image", "auto")
    calls = []

    def reply(req):
        calls.append(json.loads(req.content))
        buf = io.BytesIO()
        Image.new("RGB", (512, 512), "orange").save(buf, "PNG")
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}
        )

    ModelProvider(route.settings, httpx.MockTransport(reply)).generate_scene(Style.WARM, "花生")
    assert len(calls) == 1
    if expected:
        assert calls[0]["watermark_enabled"] is False
    else:
        assert "watermark_enabled" not in calls[0]


@pytest.mark.parametrize("mark", ["full", "corner", "none"])
def test_watermark_audit_checks_real_pixels_independently_of_flag(tmp_path, mark):
    from app.application.agents.agent import DesignAgent
    from app.application.evaluation.scene_quality import inspect_scene
    from app.domain.design.models import Brief, Profile

    buf = io.BytesIO()
    Image.new("RGB", (768, 768), "orange").save(buf, "PNG")
    raw = buf.getvalue()
    cfg = Settings(
        data=tmp_path,
        image_model="glm-image",
        image_key="fake",
        image_url="https://open.bigmodel.cn/api/paas/v4/images/generations",
        glm_watermark_free=True,
    )

    def handler(req):
        assert json.loads(req.content)["watermark_enabled"] is False
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(raw).decode()}]})

    scene = ModelProvider(cfg, httpx.MockTransport(handler)).generate_scene(Style.WARM, "小零食")
    plan = DesignAgent(None, False).compose(
        Brief(),
        Profile(
            name="多彩花生",
            category="小零食",
            original_size=(100, 180),
            method="test",
            source="test",
            color="暖棕色",
        ),
        None,
    )

    def reader(im):
        return "AI生成" if (mark == "full" or mark == "corner" and im.width < 768) else ""

    check = inspect_scene(scene, plan, reader, lambda *_: "空景")
    assert check.accepted is (mark == "none")
    assert check.watermark_enabled is False and check.mark_region == mark
    assert check.response_sha256 == hashlib.sha256(raw).hexdigest()
    if mark != "none":
        assert "去水印申请" in check.reasons[-1]


def test_shared_config_does_not_copy_or_export(source):
    before = source.read_bytes()
    cfg = with_globex(Settings(), source, chat=True, image=True)
    registry = ModelRegistry(cfg)
    assert cfg.chat_model == "deepseek-flash" and cfg.image_model == "glm-image"
    assert cfg.native_tools and cfg.chat_thinking is False
    assert registry.resolve("local").settings == Settings()
    assert registry.resolve("auto").settings == cfg
    for value in (cfg.chat_key, cfg.image_key):
        assert value and value not in repr(cfg) + str(registry.view())
    assert "UNRELATED_GLOBEX_TEST" not in os.environ
    assert source.read_bytes() == before
    assert list(source.parent.iterdir()) == [source]


def test_opt_in_and_no_key_mixing(source):
    cfg = Settings()
    assert with_globex(cfg, source.with_suffix(".missing"), chat=False, image=False) == cfg
    assert not with_globex(cfg, source, chat=True, image=False).image_key
    assert not with_globex(cfg, source, chat=False, image=True).chat_key
    for field in ("chat_url", "image_url"):
        partial = replace(cfg, **{field: "https://different.example/v1"})
        merged = with_globex(partial, source, chat=True, image=True)
        assert not getattr(merged, field.replace("_url", "_key"))
        with pytest.raises(StudioError):
            ModelRegistry(merged)
    with pytest.raises(StudioError):
        with_globex(cfg, source.parent, chat=True, image=False)


@pytest.mark.parametrize("host", ["api.deepseek.com", "open.bigmodel.cn"])
def test_globex_never_sends_keys_to_changed_host(source, host):
    source.write_text(source.read_text().replace(host, host + ".example.org"))
    with pytest.raises(StudioError):
        with_globex(Settings(), source, chat=True, image=True)


def test_live_provider_contracts(source):
    cfg = with_globex(Settings(), source, chat=True, image=True)

    def handler(req):
        payload = json.loads(req.content)
        if req.url.host == "api.deepseek.com":
            assert req.url.path == "/chat/completions"
            assert req.headers["authorization"] == "Bearer only-deepseek-test"
            assert payload["thinking"] == {"type": "disabled"}
            assert payload["tool_choice"] == "auto"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "type": "function",
                                        "function": {"name": "search_products", "arguments": "{}"},
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        assert str(req.url) == "https://open.bigmodel.cn/api/paas/v4/images/generations"
        assert req.headers["authorization"] == "Bearer only-glm-test"
        assert (
            payload["size"] == "1280x1280"
            and "n" not in payload
            and payload["model"] == "glm-image"
        )
        buffer = io.BytesIO()
        Image.new("RGB", (512, 512)).save(buffer, "PNG")
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode()}]}
        )

    provider = ModelProvider(cfg, httpx.MockTransport(handler))
    assert provider.choose_tool("system", [], "商品", [{"type": "function"}]) == (
        "search_products",
        {},
    )
    assert provider.generate_scene(Style.GARDEN, "耳机").size == (512, 512)


def test_dns_mode_does_not_expand_general_access(monkeypatch):
    addresses = ["198.18.0.12"]

    def records(*args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in addresses]

    monkeypatch.setattr(socket, "getaddrinfo", records)
    model = httpx.URL("https://api.deepseek.com/chat/completions")
    cdn = httpx.URL("https://maas-watermark-prod-new.cn-wlcb.ufileos.com/api/image")
    with pytest.raises(StudioError):
        destination(model, download=False)
    assert destination(model, download=False, model_fake_ip=True).host == addresses[0]
    assert destination(cdn, download=True, model_fake_ip=True).host == addresses[0]
    for url, download in (
        (cdn, False),
        (model, True),
        (model.copy_with(port=8080), False),
        (model.copy_with(host="api.deepseek.com.attacker.example"), False),
    ):
        with pytest.raises(StudioError):
            destination(url, download=download, model_fake_ip=True)
    for ips in (["127.0.0.1"], ["10.0.0.1"], ["198.18.0.1", "10.0.0.1"], ["198.18.0.1", "1.1.1.1"]):
        addresses[:] = ips
        with pytest.raises(StudioError):
            destination(model, download=False, model_fake_ip=True)


def test_transient_image_read_retries_get_without_credentials(monkeypatch, source):
    cfg = with_globex(Settings(model_fake_ip=True), source, chat=True, image=True)
    calls = []
    buffer = io.BytesIO()
    Image.new("RGB", (512, 512)).save(buffer, "PNG")
    monkeypatch.setattr("app.infrastructure.llm.model_connection.time.sleep", lambda _: None)

    def reply(req):
        calls.append(req.method)
        if req.method == "POST":
            assert "耳机" not in json.loads(req.content)["prompt"]
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "url": "https://maas-watermark-prod-new.cn-wlcb.ufileos.com/file.png?signature=sample"
                        }
                    ]
                },
            )
        assert "authorization" not in req.headers
        if len(calls) == 2:
            return httpx.Response(503)
        return httpx.Response(200, content=buffer.getvalue())

    provider = ModelProvider(cfg, httpx.MockTransport(reply))
    assert provider.generate_scene(Style.GARDEN, "耳机").size == (512, 512)
    assert calls == ["POST", "GET", "GET"]


def test_generation_timeout_does_not_retry_billed_post(source):
    cfg = with_globex(Settings(), source, chat=True, image=True)
    calls = []

    def timeout(req):
        calls.append(req.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("sensitive provider details")

    provider = ModelProvider(cfg, httpx.MockTransport(timeout))
    with pytest.raises(StudioError, match="计费状态未知") as exc:
        provider.generate_scene(Style.COOL, "耳机")
    assert "sensitive" not in str(exc.value)
    with pytest.raises(StudioError, match="对话模型请求超时"):
        provider.choose_tool("system", [], "咨询", [])
    assert calls == [360, 150]


def test_verification_harness_without_network(tmp_path, source):
    from fastapi.testclient import TestClient
    from PIL import ImageDraw

    from app.application.retrieval.research import ReferenceSearch
    from app.domain.retrieval.references import Product
    from app.infrastructure.vision.local import LocalVision
    from app.presentation.server import create_app
    from scripts.verify_live import EXPECTED, MeasuredProvider, verify

    class Stores:
        def find(self, category):
            return [Product("样例", "耳机", "https://example.org/item", "", ("item",))]

        def photos(self, urls):
            pic = Image.new("RGB", (600, 600), "white")
            ImageDraw.Draw(pic).rectangle((180, 80, 420, 560), fill="green")
            return {"item": pic}

    cfg = with_globex(Settings(data=tmp_path, shopping=True), source, chat=True, image=True)
    provider = MeasuredProvider(cfg)

    def reply(req):
        if req.url.host == "api.deepseek.com":
            name = EXPECTED[provider.chat_count - 1]
            fn = {"name": name, "arguments": "{}"}
            msg = {"tool_calls": [{"type": "function", "function": fn}]}
            return httpx.Response(200, json={"choices": [{"message": msg}]})
        photo = io.BytesIO()
        Image.new("RGB", (640, 640), "beige").save(photo, "PNG")
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(photo.getvalue()).decode()}]}
        )

    provider.transport = httpx.MockTransport(reply)
    app = create_app(
        cfg, provider=provider, vision=LocalVision(None), research=ReferenceSearch(Stores())
    )
    with TestClient(app) as c:
        report = verify(c, provider, tmp_path)
    assert len(report["images"]) == 4 and provider.chat_count == 3 and provider.image_count == 1
    with pytest.raises(StudioError):
        provider.request(cfg.chat_url, cfg.chat_key, {}, "对话模型")
    with pytest.raises(StudioError):
        provider.request(cfg.image_url, cfg.image_key, {}, "背景模型")
