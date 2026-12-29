import io
import json
import socket
import time
from dataclasses import replace

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image

from app.domain.design.models import StudioError
from app.domain.execution import Limits
from app.infrastructure.config import ASSETS, ROOT, MarketSettings, Settings
from app.infrastructure.llm.model_connection import destination, endpoint, parse_url
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app

CHAT = {
    "model": "chat-demo",
    "url": "https://provider.example/v1/",
    "api_key": "fake-chat-pass",
}
IMAGE = {
    "model": "glm-image",
    "url": "https://image.example/v4/images/generations",
    "api_key": "fake-image-pass",
}


def application(tmp_path, reply, *, limits=None):
    cfg = Settings(
        data=tmp_path,
        limits=limits or Limits(),
        chat_url=endpoint("chat", CHAT["url"]),
        chat_model=CHAT["model"],
        chat_key=CHAT["api_key"],
        chat_name="云端助手",
        image_url=IMAGE["url"],
        image_model=IMAGE["model"],
        image_key=IMAGE["api_key"],
    )
    return create_app(
        cfg,
        vision=LocalVision(None),
        provider=ModelProvider(cfg, transport=httpx.MockTransport(reply)),
    )


def photo():
    out = io.BytesIO()
    Image.new("RGB", (768, 768), "#bce4ff").save(out, "PNG")
    return out.getvalue()


def answer(**fields):
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(fields)}}]})


def test_chat_exhaustion_blocks_image_in_render_pool(tmp_path):
    calls = []

    def reply(request):
        calls.append(request.url.host)
        assert request.url.host == "provider.example"
        return answer(action="create", name="耳机")

    with TestClient(application(tmp_path, reply, limits=Limits(requests=1))) as client:
        result = client.post(
            "/api/chat",
            files={"image": ("sample.png", (ASSETS / "headphones.png").read_bytes(), "image/png")},
            data={"message": "生成耳机套图", "model_id": "chat"},
        )
        assert result.status_code == 200
        job = result.json()["turns"][0]["job"]
        assert job["state"] == "done"
        audit = job["plan"]["execution"]
        assert audit["blocked"] == ["模型请求"]
        assert audit["requests"] == 1 and audit["images"] == 0
        assert calls == ["provider.example"] and "本地" in job["plan"]["background"]


def test_server_routes_and_send(tmp_path):
    calls = []

    def reply(req):
        calls.append((req.method, req.url.path))
        if req.method == "GET":
            assert req.url.host == "cdn.example" and "authorization" not in req.headers
            return httpx.Response(200, content=photo())
        payload = json.loads(req.content)
        if req.url.host == "provider.example":
            assert req.headers["authorization"] == "Bearer " + CHAT["api_key"]
            assert req.url.path == "/v1/chat/completions" and payload["model"] == "chat-demo"
            return answer(
                action="create",
                name="耳机",
                headline="听见好时光",
                style="cool",
                scene_prompt="米色石台，右侧有竹影",
            )
        assert req.headers["authorization"] == "Bearer " + IMAGE["api_key"]
        if "sample" not in payload["prompt"]:
            assert "米色石台，右侧有竹影" in payload["prompt"]
            assert "听见好时光" not in payload["prompt"] and "制作套图" not in payload["prompt"]
        assert payload["model"] == "glm-image" and payload["size"] == "1280x1280"
        return httpx.Response(200, json={"data": [{"url": "https://cdn.example/img.png?sig=fake"}]})

    app = application(tmp_path, reply)
    with TestClient(app) as client:
        view = client.get("/api/models").json()
        assert view == {
            "default_id": "auto",
            "models": [
                {"id": "auto", "name": "自动选择"},
                {"id": "chat", "name": "云端助手"},
                {"id": "local", "name": "本地助手"},
            ],
        }
        assert not calls
        result = client.post(
            "/api/chat",
            files={"image": ("sample.png", (ASSETS / "headphones.png").read_bytes(), "image/png")},
            data={"message": "制作套图", "model_id": "chat"},
        )
        assert result.status_code == 200, result.text
        turn = result.json()["turns"][0]
        assert turn["model"] == "云端助手"
        for _ in range(150):
            job = client.get("/api/jobs/" + turn["job"]["id"]).json()
            if job["state"] in ("failed", "done"):
                break
            time.sleep(0.05)
        assert job["state"] == "done", job
        assert job["plan"]["shots"][0]["text"]["headline"] == "听见好时光"
        assert job["plan"]["background"] == "模型空景光色 · 原图实物合成"
        audit = job["plan"]["execution"]
        assert audit["requests"] == 2 and audit["images"] == 1
        assert {"agent", "direction", "image", "stage"} <= audit["prompts"].keys()
        assert calls == [
            ("POST", "/v1/chat/completions"),
            ("POST", "/v4/images/generations"),
            ("GET", "/img.png"),
        ]
        assert not any(k["api_key"] in result.text for k in (CHAT, IMAGE))
    assert not (tmp_path / ".secrets").exists()


def test_server_cannot_be_reconfigured_by_clients(tmp_path):
    seen = []

    def reply(req):
        seen.append(str(req.url))
        return httpx.Response(401, text="invalid " + CHAT["api_key"])

    with TestClient(application(tmp_path, reply)) as c:
        for path in ["chat", "image", "markets", "chat/test", "image/test", "chat/reset"]:
            method = c.post if "/" in path else c.put
            assert method("/api/models/" + path, json=CHAT).status_code in (404, 405)
        for key in ("url", "api_key", "model", "mode", "revision", "chat", "model_id"):
            response = c.post("/api/chat", data={"message": "test", key: CHAT["api_key"]})
            assert response.status_code == 422 and CHAT["api_key"] not in response.text
        assert (
            c.post("/api/chat", data={"message": "test", "model_id": ["local", "chat"]}).status_code
            == 422
        )
        assert (
            c.post(
                "/api/jobs", files={"image": ("file.png", photo())}, data={"url": CHAT["url"]}
            ).status_code
            == 422
        )
        assert not seen
        response = c.post("/api/chat", data={"message": "test", "model_id": "chat"})
        assert (
            response.status_code == 422
            and CHAT["api_key"] not in response.text
            and "401" in response.text
        )
        assert seen == ["https://provider.example/v1/chat/completions"]


def test_env_override_and_snapshot_isolation(tmp_path, monkeypatch):
    catalog = tmp_path / "models.toml"
    catalog.write_text(
        '[[models]]\nid="quick"\nname="快速"\nendpoint="https://example.org/chat"\nmodel="private-name"\nkey_env="STUDIO_QUICK_KEY"'
    )
    cfg = Settings(data=tmp_path, catalog=catalog)
    monkeypatch.delenv("STUDIO_QUICK_KEY", raising=False)
    assert len(ModelRegistry(cfg).view()["models"]) == 2
    with pytest.raises(StudioError):
        ModelRegistry(replace(cfg, default_id="quick"))
    monkeypatch.setenv("STUDIO_QUICK_KEY", "hidden-secret")
    reg = ModelRegistry(replace(cfg, default_id="quick"))
    monkeypatch.setenv("STUDIO_QUICK_KEY", "rotated")
    assert reg.resolve().settings.chat_key == "hidden-secret"
    assert reg.resolve("auto").settings.chat_model == "private-name"
    assert reg.resolve("local").settings == Settings(data=tmp_path)
    assert reg.view()["default_id"] == "quick"
    assert all(
        s not in str(reg.view()) for s in ["secret", "private-name", "example.org", "STUDIO_"]
    )
    assert "hidden-secret" not in repr(reg.resolve())
    with pytest.raises(StudioError):
        reg.resolve("private-name")
    catalog.write_text((catalog.read_text() + "\n") * 2)
    with pytest.raises(StudioError):
        ModelRegistry(cfg)


def test_legacy_is_opt_in_read_only_and_never_mix_credentials(tmp_path):
    folder = tmp_path / ".secrets"
    folder.mkdir()
    key = Fernet.generate_key()
    (folder / "models.key").write_bytes(key)
    record = {"url": "https://example.org/chat", "key": "old-key", "model": "old", "active": True}
    raw = json.dumps(
        {"revision": 2, "connections": {"chat": record, "image": dict(record, active=False)}}
    )
    enc = Fernet(key).encrypt(raw.encode())
    (folder / "models.enc").write_bytes(enc)
    cfg = Settings(data=tmp_path)
    assert not ModelRegistry(cfg).resolve().settings.chat_url
    cfg = replace(cfg, use_legacy=True)
    saved = ModelRegistry(cfg).resolve().settings
    assert saved.chat_key == "old-key" and not saved.image_url
    with pytest.raises(StudioError):
        ModelRegistry(replace(cfg, chat_url="https://other.example/chat", chat_model="new"))
    assert (folder / "models.enc").read_bytes() == enc


@pytest.mark.parametrize("flag", ["taobao", "jd", "amazon"])
def test_unconfigured_market_rejected(flag):
    with pytest.raises(StudioError):
        ModelRegistry(Settings(shopping=True, markets=MarketSettings(**{flag: True})))


@pytest.mark.parametrize(
    "address",
    [
        "https://user:pass@example.org",
        "https://example.org?key=123",
        "http://example.org/v1",
        "https://10.0.0.1",
        "file:///var/test",
        "https://example.org/#secret",
        "https://example.org/images/generations",
    ],
)
def test_invalid_addresses(address):
    with pytest.raises(StudioError):
        endpoint("chat", address)


def test_egress_filters_and_pinning(monkeypatch):
    assert (
        endpoint("chat", "http://127.0.0.1:4567/v1") == "http://127.0.0.1:4567/v1/chat/completions"
    )
    assert (
        endpoint("image", "https://host.example/v1/images/generations/")
        == "https://host.example/v1/images/generations"
    )
    with pytest.raises(StudioError):
        parse_url("https://127.0.0.1/a", download=True)
    url = parse_url("https://static.example/file?token=test", download=True)

    def records(*args, **kw):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", records)
    with pytest.raises(StudioError):
        destination(url, download=True)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))],
    )
    assert str(destination(url, download=True)) == "https://1.1.1.1/file?token=test"


def test_no_key_in_persisted_replies(tmp_path):
    def reply(req):
        return answer(action="answer", answer=CHAT["api_key"])

    with TestClient(application(tmp_path, reply)) as c:
        response = c.post("/api/chat", data={"model_id": "chat", "message": "你好"})
        assert response.status_code == 422 and CHAT["api_key"] not in response.text
        assert not c.get("/api/threads").json()


def test_settings_from_backend_environment(tmp_path, monkeypatch):
    import os

    from app.infrastructure import config

    # This case deliberately loads a temporary .env, even when the host blocks dotenv.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for k in list(os.environ):
        if k.startswith("STUDIO_"):
            monkeypatch.delenv(k)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/models.toml").write_text("models = []")
    (tmp_path / ".env").write_text(
        "STUDIO_CHAT_URL=https://model.example/chat\nSTUDIO_CHAT_MODEL=chat-v1\nSTUDIO_CHAT_KEY=test-only-secret\n"
        "STUDIO_CHAT_NAME=智能设计\nSTUDIO_CHAT_NATIVE_TOOLS=1\nSTUDIO_DEFAULT_MODEL=chat\n"
        "STUDIO_TAOBAO=1\nSTUDIO_JD=on\nSTUDIO_AMAZON=true\n"
        "STUDIO_ONEBOUND_KEY=fake-ob-key\nSTUDIO_ONEBOUND_SECRET=fake-ob-secret\nSTUDIO_SCRAPELY_KEY=fake-amazon-key\n"
    )
    # 让 monkeypatch 在测试结束后恢复 dotenv 在进程内添加的变量。
    for line in (tmp_path / ".env").read_text().splitlines():
        k = line.split("=")[0]
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    cfg = Settings.load()
    reg = ModelRegistry(cfg)
    assert cfg.native_tools and reg.resolve().name == "智能设计"
    assert cfg.markets.enabled_platforms() == ["taobao", "jd", "amazon"]
    assert cfg.markets.onebound_secret == "fake-ob-secret"
    assert all(
        w not in str(reg.view()) for w in ("fake-", "secret", "model.example", "chat-v1", "jd")
    )
    monkeypatch.setenv("STUDIO_SHOPPING", "0")
    assert not Settings.load().shopping


def test_catalog_switches_backend_only_and_keeps_history(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_DEEPSEEK_KEY", "test-first-secret")
    monkeypatch.setenv("STUDIO_QWEN_KEY", "test-second-secret")
    cfg = Settings(data=tmp_path, catalog=ROOT / "configs/models.toml")
    requests = []

    def reply(req):
        body = json.loads(req.content)
        if req.url.host == "api.deepseek.com":
            assert body["thinking"] == {"type": "disabled"}
        else:
            assert "thinking" not in body
        requests.append((req.url.host, body["model"], req.headers["authorization"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": "可以做一张主图。"}}]})

    with TestClient(
        create_app(
            cfg,
            vision=LocalVision(None),
            provider=ModelProvider(cfg, transport=httpx.MockTransport(reply)),
        )
    ) as client:
        catalog = client.get("/api/models")
        assert [item["id"] for item in catalog.json()["models"]] == [
            "auto",
            "deepseek",
            "qwen",
            "local",
        ]
        assert not requests
        thread = ""
        for model_id in ("auto", "qwen", "local"):
            result = client.post(
                "/api/chat", data={"message": "你好", "thread": thread, "model_id": model_id}
            )
            assert result.status_code == 200, result.text
            thread = result.json()["id"]
        assert requests == [
            ("api.deepseek.com", "deepseek-flash", "Bearer test-first-secret"),
            ("dashscope.aliyuncs.com", "qwen-plus", "Bearer test-second-secret"),
        ]
        public = catalog.text + result.text + client.get("/openapi.json").text
        assert not any(
            v in public
            for v in [
                "first-secret",
                "second-secret",
                "deepseek-flash",
                "qwen-plus",
                "api.deepseek.com",
                "aliyuncs.com",
                "api_key",
                "/api/models/",
            ]
        )
        assert [turn["model"] for turn in result.json()["turns"]] == [
            "DeepSeek Flash",
            "通义千问 Plus",
            "本地助手",
        ]


def test_split_options_are_public_and_server_validated(tmp_path):
    def unexpected(req):
        pytest.fail("unexpected provider request")

    with TestClient(application(tmp_path, unexpected)) as api:
        response = api.get("/api/model-options")
        options = response.json()
        assert options["defaults"] == {
            "chat_model_id": "auto",
            "image_model_id": "image",
            "search_mode": "auto",
        }
        assert [item["id"] for item in options["chat_models"]] == ["auto", "chat", "local"]
        assert [item["id"] for item in options["image_models"]] == ["image", "local"]
        assert [item["id"] for item in options["search_modes"]] == ["auto", "local", "off"]
        assert all(
            set(item) == {"id", "name"} for k, v in options.items() if k != "defaults" for item in v
        )
        assert ".example" not in response.text and "fake-" not in response.text
        defaults = options["defaults"]
        for fields in (
            {"chat_model_id": "local"},
            {**defaults, "chat_model_id": "public"},
            {**defaults, "image_model_id": "chat"},
            {**defaults, "search_mode": "web"},
            {**defaults, "model_id": "auto"},
            {**defaults, "search": "true"},
            {**defaults, "image_key": "fake-secret"},
            {**defaults, "chat_url": "https://invalid.example"},
            {**defaults, "chat_model_id": ["auto", "local"]},
        ):
            result = api.post("/api/runs", data={"message": "你好", **fields})
            assert result.status_code == 422, result.text
            assert "fake-secret" not in result.text and ".example" not in result.text
        assert api.get("/api/threads").json() == []


def test_split_chat_and_image_calls_follow_each_turn(tmp_path):
    sent = []

    def reply(req):
        if req.method == "GET":
            assert req.url.host == "cdn.example" and "authorization" not in req.headers
            return httpx.Response(200, content=photo())
        body = json.loads(req.content)
        sent.append((body["model"], req.headers["authorization"]))
        if body["model"] == "chat-demo":
            assert req.url.host == "provider.example"
            return answer(action="create", name="耳机", style="cool")
        assert req.url.host == "image.example"
        return httpx.Response(200, json={"data": [{"url": "https://cdn.example/image.png"}]})

    with TestClient(application(tmp_path, reply)) as api:
        thread = ""

        def make(chat, image, mode="off", message="给耳机做一套商品图"):
            nonlocal thread
            sent.clear()
            response = api.post(
                "/api/chat",
                data={
                    "message": message,
                    "thread": thread,
                    "chat_model_id": chat,
                    "image_model_id": image,
                    "search_mode": mode,
                },
                files={
                    "image": (
                        "headphones.png",
                        (ASSETS / "headphones.png").read_bytes(),
                        "image/png",
                    )
                },
            )
            assert response.status_code == 200, response.text
            thread = response.json()["id"]
            turn = response.json()["turns"][-1]
            assert turn["job"]["state"] == "done"
            assert "fake-" not in response.text
            return turn

        chat_call = ("chat-demo", "Bearer " + CHAT["api_key"])
        image_call = ("glm-image", "Bearer " + IMAGE["api_key"])
        turn = make("chat", "local")
        assert sent == [chat_call] and turn["job"]["plan"]["brief"]["mode"] == "local"
        assert turn["run"]["selection"] == {
            "chat": "云端助手",
            "image": "本地合成",
            "search": "关闭检索",
        }
        turn = make("local", "image")
        assert sent == [image_call] and turn["job"]["plan"]["brief"]["mode"] == "model"
        assert turn["model"] == "本地助手"
        turn = make("auto", "image", "auto", "只查本地双库，给耳机做一套商品图")
        assert sent == [chat_call, image_call]
        assert turn["run"]["selection"]["search"] == "仅本地双库"
        turn = make("chat", "image", "off", "完全离线，给耳机做一套商品图")
        assert not sent and turn["model"] == "本地助手"
        assert turn["run"]["selection"]["search"] == "关闭检索"
        assert (
            api.get("/api/threads/" + thread).json()["turns"][1]["run"]["selection"]["image"]
            == "GLM-Image"
        )


def test_split_image_catalog_and_access_boundaries(tmp_path, monkeypatch):
    catalog = tmp_path / "options.toml"
    catalog.write_text("""
[[image_models]]
id="studio"
name="影棚"
endpoint="https://image.example/v1/images/generations"
model="studio-v1"
key_env="STUDIO_DEMO_KEY"
""")
    cfg = Settings(
        data=tmp_path,
        catalog=catalog,
        shopping=True,
        discovery=("jd",),
        reference_url="https://vision.example/chat/completions",
        reference_model="vision",
        reference_key="server-only",
        markets=MarketSettings(jd=True, onebound_key="foo", onebound_secret="bar"),
    )
    monkeypatch.delenv("STUDIO_DEMO_KEY", raising=False)
    assert ModelRegistry(cfg).options()["image_models"] == [{"id": "local", "name": "本地合成"}]
    monkeypatch.setenv("STUDIO_DEMO_KEY", "server-only")
    registry = ModelRegistry(cfg)
    local = registry.combine("local", "local", "local").settings
    assert not local.reference_key and not local.image_key and not local.shopping
    assert not local.markets.onebound_key and not local.discovery
    remote = registry.combine("local", "studio", "web").settings
    assert remote.image_model == "studio-v1" and remote.image_key == "server-only"
    assert remote.discovery == ("jd",) and not remote.vector_search
    assert not remote.chat_key and not remote.markets.onebound_key
    assert not registry.combine("auto", "studio", "off").settings.reference_key
    assert "server-only" not in str(registry.options()) and not cfg.image_key
