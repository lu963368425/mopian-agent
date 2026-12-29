import base64
import io
import json
import time
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.domain.design.models import MAX_BYTES, SIZE, Brief, Profile, StudioError, Style
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.persistence.storage import JobStore
from app.infrastructure.vision.local import LocalVision, decode
from app.presentation.server import create_app


def fixture_image(*, alpha=False, blank=False, fmt="PNG", size=(600, 450)):
    pic = Image.new("RGBA" if alpha else "RGB", size, (255, 255, 255, 0) if alpha else "white")
    if not blank:
        draw = ImageDraw.Draw(pic)
        draw.rounded_rectangle((65, 70, 530, 377), radius=50, fill="#315a9d")
        draw.ellipse((280, 135, 395, 250), fill=(0, 0, 0, 0) if alpha else "white")
    data = io.BytesIO()
    pic.save(data, fmt)
    return data.getvalue()


def create(client, image, **params):
    response = client.post("/api/jobs", files={"image": ("a.png", image, "image/png")}, data=params)
    assert response.status_code == 202, response.text
    key = response.json()["id"]
    limit = time.monotonic() + 20
    previous = 0
    while time.monotonic() < limit:
        row = client.get("/api/jobs/" + key).json()
        if row["state"] in ("done", "failed"):
            return row
        assert row["progress"] >= previous
        previous = row["progress"]
        time.sleep(0.05)
    pytest.fail("任务超时")


@pytest.fixture(scope="module")
def local(tmp_path_factory):
    cfg = Settings(data=tmp_path_factory.mktemp("local"))
    with TestClient(create_app(cfg, vision=LocalVision(None))) as c:
        yield c


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_input_preserves_dimensions(fmt):
    img = decode(fixture_image(fmt=fmt, size=(1650, 1200)))
    assert img.size == (1650, 1200) and img.mode == "RGBA"
    assert not img.info


@pytest.mark.parametrize("alpha", [True, False])
def test_hole_and_primary_color(tmp_path, alpha):
    img = decode(fixture_image(alpha=alpha))
    profile, subject = LocalVision(None).analyze(tmp_path / "input.png", img, "")
    assert profile.color == "蓝色"
    assert subject.getpixel((325 - 65, 155 - 70))[3] == 0
    assert subject.getpixel((85, 120)) == (49, 90, 157, 255)
    assert profile.method == ("原图透明通道" if alpha else "纯色背景分离")
    assert profile.source == "通用文案"


def test_api_edit_and_zip(local):
    row = create(
        local, fixture_image(alpha=True), name="示例手包", style="cool", selling_points="蓝色、圆角"
    )
    assert row["state"] == "done", row
    url = "/api/jobs/" + row["id"]
    assert row["plan"]["shots"][1]["text"] is None
    assert row["plan"]["shots"][2]["text"] == {"headline": "蓝色", "subtitle": "圆角"}
    assert local.get(url + "/files/input.png").status_code == 404
    assert local.get(url + "/files/cutout.png").headers["content-type"] == "image/png"
    original = {
        s["kind"]: local.get(url + "/files/" + s["kind"] + ".jpg").content
        for s in row["plan"]["shots"]
    }
    assert Image.open(io.BytesIO(original["white"])).getpixel((2, 2)) == (255, 255, 255)
    payload = {"headline": "细看工艺", "subtitle": "全新文案"}
    assert local.patch(url + "/shots/white", json=payload).status_code == 422
    assert local.patch(url + "/shots/detail", json={"headline": "   "}).status_code == 422
    edited = local.patch(url + "/shots/detail", json=payload).json()
    assert edited["version"] == row["version"] + 1
    response = local.get(url + "/download")
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert len(archive.namelist()) == 5 and archive.testzip() is None
        plan = json.loads(archive.read("设计方案.json"))
        assert plan["shots"][3]["text"] == payload
        for i, s in enumerate(plan["shots"], 1):
            raw = archive.read(f"{i:02}-{s['label']}.jpg")
            assert Image.open(io.BytesIO(raw)).size == (SIZE, SIZE)
            assert (raw != original[s["kind"]]) == (s["kind"] == "detail")
    assert any(j["id"] == row["id"] for j in local.get("/api/jobs").json())


def test_vary_style(local):
    assert len({local.get("/api/styles/" + s).content for s in Style}) == 3
    assert local.get("/api/jobs/demo/files/scene.jpg").status_code == 200
    assert local.patch("/api/jobs/demo/shots/scene", json={"headline": "只读"}).status_code == 409


def test_expected_failure(local):
    row = create(local, fixture_image(blank=True))
    assert row["state"] == "failed" and "商品主体" in row["message"]
    assert local.get("/api/jobs/" + row["id"] + "/download").status_code == 409


@pytest.mark.parametrize(
    "data,form,expected",
    [
        (b"fake", {}, 422),
        (b"fake", {"style": "illegal"}, 422),
        (b"fake", {"mode": "model"}, 422),
        (b"fake", {"name": "字" * 25}, 422),
        (fixture_image(blank=True, size=(96, 120)), {}, 422),
    ],
)
def test_invalid(local, data, form, expected):
    assert (
        local.post("/api/jobs", files={"image": ("x.png", data)}, data=form).status_code == expected
    )


def test_large_and_origin(local):
    assert (
        local.post(
            "/api/jobs", content=b"abc", headers={"Origin": "https://external.invalid"}
        ).status_code
        == 403
    )
    assert (
        local.post("/api/jobs", files={"image": ("x.png", b"x" * (MAX_BYTES + 1))}).status_code
        == 413
    )
    assert local.get("/api/config", headers={"Host": "external.invalid"}).status_code == 400


def test_restart(tmp_path):
    store = JobStore(tmp_path)
    store.create("uncompleted")
    store.update("uncompleted", "running", 44, "分析中")
    assert JobStore(tmp_path).get("uncompleted")["state"] == "failed"


@pytest.mark.parametrize("blank", [False, True])
def test_model_flow_and_no_repeated_billing(tmp_path, blank):
    # 模拟推理接口，检查请求契约、数据边界和模型模式下的整套工作流。
    cfg = Settings(
        tmp_path,
        "https://example.invalid/vision",
        "vl",
        "key-a",
        "https://example.invalid/image",
        "paint",
        "key-b",
    )
    calls = []

    def handle(request):
        calls.append(request.url.path)
        body = json.loads(request.content)
        if request.url.path == "/vision":
            assert request.headers["authorization"] == "Bearer key-a"
            content = body["messages"][0]["content"]
            img = Image.open(
                io.BytesIO(base64.b64decode(content[1]["image_url"]["url"].split(",")[1]))
            )
            assert max(img.size) <= 768
            reply = json.dumps({"category": "手袋", "headline": "自有节奏", "detail": "近看弧线"})
            return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})
        assert request.headers["authorization"] == "Bearer key-b"
        assert "手袋" not in body["prompt"] and "image_url" not in body
        assert "Completely empty" in body["prompt"]
        assert "私有卖点" not in body["prompt"]
        plate = io.BytesIO()
        Image.new("RGB", (512, 512), "white" if blank else "wheat").save(plate, "PNG")
        encoded = base64.b64encode(plate.getvalue()).decode()
        return httpx.Response(200, json={"data": [{"b64_json": encoded}]})

    provider = ModelProvider(cfg, transport=httpx.MockTransport(handle))
    with TestClient(create_app(cfg, vision=LocalVision(None), provider=provider)) as c:
        assert "key-a" not in c.get("/api/config").text
        assert not calls
        row = create(
            c,
            fixture_image(alpha=True, size=(1100, 950)),
            model_id="auto",
            style="warm",
            selling_points="私有卖点",
        )
        assert row["state"] == "done", row
        assert row["plan"]["profile"]["name"] == "手袋"
        assert row["plan"]["shots"][0]["text"]["headline"] == "自有节奏"
        assert (tmp_path / "jobs" / row["id"] / "background.png").exists() == (not blank)
        check = row["plan"]["scene_checks"]["scene"]
        assert check["accepted"] == (not blank)
        if blank:
            assert "背景为纯黑或纯白" in check["reasons"]
            assert "本地" in row["plan"]["background"]
        response = c.patch("/api/jobs/" + row["id"] + "/shots/scene", json={"headline": "新文案"})
        assert response.status_code == 200
        assert calls == ["/vision", "/image"]


@pytest.mark.parametrize("status", [200, 429])
def test_reject_url_and_errors(status, tmp_path):
    cfg = Settings(data=tmp_path, image_url="https://example.invalid/generate", image_model="x")
    provider = ModelProvider(
        cfg,
        httpx.MockTransport(
            lambda _: httpx.Response(
                status, json={"data": [{"url": "https://example.invalid/test.png"}]}
            )
        ),
    )
    with pytest.raises(StudioError):
        provider.generate_scene(Style.WARM, "手袋")


def test_no_fabricated_specs():
    profile = Profile(
        name="杯子",
        category="杯子",
        color="蓝色",
        method="抠图",
        source="手动填写",
        original_size=(400, 400),
    )
    plan = DesignAgent(None, False).plan(Brief(name="杯子"), profile, Image.new("RGB", (4, 4)))
    for term in ["毫升", "ml", "保温", "防漏", "陶瓷"]:
        assert term not in plan.model_dump_json()


def test_title_uses_actual_shape():
    from app.infrastructure.rendering.compositor import add_subject

    # 同样的包围盒，头部收窄的物品能容下更大的标题，方形包装要缩短可用宽度。
    rectangular = Image.new("RGBA", (700, 1100), "blue")
    tapered = rectangular.copy()
    ImageDraw.Draw(tapered).rectangle((0, 0, 200, 240), fill=(0, 0, 0, 0))
    background = Image.new("RGB", (SIZE, SIZE))
    box = (552, 247, 948, 1165)
    normal = add_subject(background, rectangular, box, False)
    assert normal + 100 < (552 + (948 - round(700 * 1165 / 1100)) // 2)
    assert add_subject(background, tapered, box, False) > normal + 150


def test_unverified_capacity_blocked_before_image_call():
    from app.domain.design.models import Concept

    class Fake:
        def concept(self, *args):
            return Concept(category="随行杯", headline="500ml容量", detail="杯身细节")

    profile = Profile(
        name="杯子",
        category="杯子",
        color="蓝色",
        method="抠图",
        source="手动填写",
        original_size=(400, 400),
    )
    with pytest.raises(StudioError, match="未经确认"):
        DesignAgent(Fake(), True).plan(Brief(mode="model"), profile, Image.new("RGB", (2, 2)))
