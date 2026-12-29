"""分镜约束、附图证据和排版选择。全部测试在隔离目录中运行。"""

import io
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.design.creative import direct
from app.application.product.materials import prepare_materials
from app.application.product.product_source import bind_source
from app.domain.design.models import Brief, DesignPlan, Kind, Profile, StudioError
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.rendering.edition import select_layout
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


def step(*_):
    pass


def primary(folder: Path, name="多彩花生"):
    img = Image.new("RGBA", (255, 455), "#ff9911")
    ImageDraw.Draw(img).rectangle((35, 90, 224, 190), fill="white")
    img.save(folder / "cutout.png")
    profile = Profile(
        name=name,
        category="未确认",
        source="fixture",
        color="黄色",
        method="fixture",
        original_size=img.size,
    )
    plan = DesignAgent(None, False).compose(Brief(name=name, auto_style=True), profile, None)
    bind_source(plan, folder, img)
    return plan, img


def fixture_tiles():
    # 几何测试色块，只模拟检测器输出，不用于成品或模型精度验证。
    im = Image.new("RGBA", (660, 240))
    d = ImageDraw.Draw(im)
    for i in range(4):
        x = 20 + i * 159
        d.ellipse((x, 50, x + 130, 179), fill="#944211")
        d.ellipse((x + 24, 55, x + 100, 140), fill="#fec345")
    return im


class Checker:
    @staticmethod
    def matches_particle(tile, shape):
        return shape == "彩色裹衣花生"

    @staticmethod
    def detail_similarity(main, detail):
        return 0.91


@pytest.mark.parametrize(
    ("name", "family", "theme"),
    [
        ("电动牙刷", "living", "linen"),
        ("香水", "beauty", "silk"),
        ("耳机", "digital", "prism"),
        ("未知", "general", "sunlit"),
        ("多彩花生", "snack", "sunlit"),
    ],
)
def test_strategy(tmp_path, name, family, theme):
    plan, _ = primary(tmp_path, name)
    direct(plan, tmp_path, None, "", step)
    assert plan.creative.story.family == family
    assert plan.creative.story.scene.setting == theme
    assert plan.creative.story.prop == ("none" if family == "snack" else "plinth")


def vision_story():
    return {
        "family": "snack",
        "prop": "boat",
        "scene": {"setting": "comic", "anchor": "left", "focus": "name"},
        "feature": {"setting": "botanical", "anchor": "right", "focus": "occasion"},
        "detail": {"setting": "sunlit", "anchor": "left", "focus": "detail"},
    }


@pytest.mark.parametrize("invalid", [False, True])
def test_vision_inputs_are_bounded_and_untrusted(tmp_path, invalid):
    plan, _ = primary(tmp_path)
    messages = []

    def handler(req):
        data = json.loads(req.content)
        messages.append(data["messages"][0]["content"])
        result = vision_story()
        if invalid:
            result["freeform"] = "不可信文字"
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    cfg = Settings(
        data=tmp_path,
        reference_model="glm-test",
        reference_key="mock-only",
        reference_url="https://mock.invalid/v1/chat/completions",
    )
    provider = ModelProvider(cfg, httpx.MockTransport(handler))
    direct(plan, tmp_path, provider, "message-never-forwarded", step)
    assert not messages
    plan.brief.mode = "model"
    direct(plan, tmp_path, provider, "message-never-forwarded", step)
    assert len(messages) == 1 and len(messages[0]) == 2
    assert "message-never-forwarded" not in str(messages)
    assert "本地设计资料" in messages[0][0]["text"]
    assert plan.creative.evidence["scene"][0].guidance in messages[0][0]["text"]
    assert messages[0][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert plan.creative.source == ("fallback" if invalid else "vision")
    assert plan.creative.story.scene.setting == ("sunlit" if invalid else "comic")
    assert plan.creative.story.prop == "none" and "不可信文字" not in plan.model_dump_json()


def test_vision_parameters_reach_verified_raster(tmp_path):
    plan, img = primary(tmp_path)
    plan.brief.mode = "model"
    cfg = Settings(
        data=tmp_path,
        reference_model="test",
        reference_url="https://mock.invalid/v1/chat/completions",
        reference_key="fixture-secret",
    )
    calls = []

    def reply(req):
        text = json.loads(req.content)["messages"][0]["content"][0]["text"]
        assert "本地设计资料" in text and "fixture-secret" not in text
        calls.append(text)
        story = vision_story()
        story["scene"].update(scale=72, split=54, lift=2, typeface="serif", light_axis="halo")
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(story)}}]})

    direct(plan, tmp_path, ModelProvider(cfg, httpx.MockTransport(reply)), "", step)
    canvas = select_layout(tmp_path, plan, plan.shots[0], img)
    assert len(calls) == 1 and plan.creative.source == "vision"
    assert plan.creative.story.scene.light_axis == "halo"
    assert plan.creative.story.prop == "none"
    result = plan.checks[Kind.SCENE]
    assert 0.69 <= result.long_edge <= 0.72 and result.bounds[2] < 900
    assert result.source_match and not result.particles and result.checked_pixels > 0
    assert canvas.size == (1600, 1600)


def encoded(im):
    data = io.BytesIO()
    im.save(data, "PNG")
    return "photo.png", data.getvalue(), "image/png"


@pytest.mark.parametrize("text,prop", [("纸船", "boat"), ("餐盘", "plate")])
def test_serving_is_real_and_cannot_be_modified(tmp_path, text, prop):
    plan, im = primary(tmp_path)
    plan.campaign = "snack"
    prepare_materials(plan, tmp_path, {"loose": fixture_tiles()}, Checker(), None, text)
    direct(plan, tmp_path, None, text, step)
    assert plan.creative.story.prop == prop
    assert plan.materials[0].accepted and len(plan.materials[0].boxes) == 4
    page = select_layout(tmp_path, plan, plan.shots[0], im)
    assert page.size == (1600, 1600) and plan.checks[Kind.SCENE].particles == 4
    rows = plan.creative.options["scene"]
    assert len(rows) == 2 and 100 >= rows[0].score >= rows[1].score > 0
    assert plan.checks[Kind.SCENE].source_match
    im.save(tmp_path / "material-loose.png")
    with pytest.raises(StudioError, match="附图已变化"):
        select_layout(tmp_path, plan, plan.shots[0], im)


def test_an_unsafe_option_does_not_discard_a_safe_layout(tmp_path, monkeypatch):
    from app.infrastructure.rendering import edition
    from app.infrastructure.rendering.layout import UnsafeLayout

    plan, img = primary(tmp_path, "香水")
    direct(plan, tmp_path, None, "", step)
    original = edition.editorial

    def reject_first(*args):
        if args[-1] == 0:
            raise UnsafeLayout("反差不足")
        return original(*args)

    monkeypatch.setattr(edition, "editorial", reject_first)
    select_layout(tmp_path, plan, plan.shots[0], img)
    assert [i.variant for i in plan.creative.options["scene"]] == [1]
    assert plan.checks[Kind.SCENE].source_match


def test_rejection(tmp_path):
    plan, im = primary(tmp_path)
    prepare_materials(
        plan, tmp_path, {"loose": fixture_tiles(), "detail": im}, Checker(), lambda _: "logo", ""
    )
    direct(plan, tmp_path, None, "用纸船", step)
    assert not any(row.accepted for row in plan.materials)
    assert not list(tmp_path.glob("material-*"))
    assert plan.creative.story.prop == "none"


def test_multi_photo_routes_and_revision(tmp_path, monkeypatch):
    monkeypatch.setattr("app.composition.FoodCheck", lambda *_: Checker())
    monkeypatch.setattr("app.composition.Sam2", lambda _: None)
    monkeypatch.setattr(
        "app.composition.read_package",
        lambda _, img: "多彩花生 粒粒香脆" if img.height > 400 else "",
    )
    cfg = Settings(data=tmp_path, vector_search=False, semantic_search=False)
    args = {"chat_model_id": "local", "image_model_id": "local", "search_mode": "off"}
    _, img = primary(tmp_path)
    files = {
        "image": encoded(img),
        "loose": encoded(fixture_tiles()),
        "detail": encoded(img.crop((0, 0, 240, 237))),
    }
    with TestClient(create_app(cfg, vision=LocalVision(None))) as client:
        assert (
            client.post(
                "/api/chat", files={"loose": files["loose"]}, data={"message": "生成"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                files=[
                    ("image", files["image"]),
                    ("detail", files["detail"]),
                    ("detail", files["detail"]),
                ],
            ).status_code
            == 422
        )
        r = client.post("/api/runs", files=files, data=args)
        assert r.status_code == 202, r.text[:300]
        thread = r.json()["id"]
        for _ in range(400):
            turn = client.get("/api/threads/" + thread).json()["turns"][-1]
            if turn["run"]["state"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert turn["run"]["state"] == "done", turn["answer"]
        job = turn["job"]
        plan = DesignPlan.model_validate(job["plan"])
        assert len(plan.materials) == 2 and all(row.accepted for row in plan.materials)
        assert plan.checks[Kind.SCENE].particles == 4
        assert all(len(rows) == 2 for rows in plan.creative.options.values())
        assert set(plan.creative.options) == {"scene", "feature", "detail"}
        assert plan.checks[Kind.WHITE].particles == 0
        assert (
            client.get("/api/jobs/" + job["id"] + "/files/material-detail.png").status_code == 404
        )
        result = client.post(
            "/api/chat", data=dict(args, thread=thread, message="把第四张标题改成「近看」")
        )
        assert result.status_code == 200, result.text[:250]
        updated = result.json()["turns"][-1]["job"]
        assert updated["id"] != job["id"]
        assert updated["plan"]["materials"] == job["plan"]["materials"]
        assert updated["plan"]["shots"][-1]["text"]["headline"] == "近看"
        assert (tmp_path / "jobs" / updated["id"] / "material-detail.png").is_file()
        direct_job = client.post("/api/jobs", files=files, data=dict(args, name="多彩花生"))
        assert direct_job.status_code == 202
        info = direct_job.json()
        for _ in range(400):
            info = client.get("/api/jobs/" + info["id"]).json()
            if info["state"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert info["state"] == "done", info["message"]
        assert len(info["plan"]["materials"]) == 2 and all(
            m["accepted"] for m in info["plan"]["materials"]
        )
