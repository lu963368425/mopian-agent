"""零提示词、商品依据、可编辑性与旧作品兼容。"""

from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.design.art import plan_campaign, prepare_copy
from app.application.product.product_source import bind_source
from app.application.usecases.conversation import apply_direction
from app.domain.design.models import Brief, Copy, DesignPlan, StudioError, Style
from app.domain.session.chat import Direction
from app.infrastructure.config import Settings
from app.infrastructure.rendering.layout import compose
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


def upload():
    im = Image.new("RGBA", (560, 900))
    ImageDraw.Draw(im).rounded_rectangle((55, 35, 505, 865), radius=24, fill="#e67413")
    buf = BytesIO()
    im.save(buf, "PNG")
    return {"image": ("unknown.png", buf.getvalue(), "image/png")}


def test_empty_message_auto_concept_through_api(tmp_path, monkeypatch):
    calls = []

    def read(_, image):
        calls.append(image.size)
        return "多彩花生 粒粒香脆 一个都不想放过 0脂肪 100元"

    monkeypatch.setattr("app.composition.read_package", read)
    monkeypatch.setattr("app.composition.Sam2", lambda _: None)
    cfg = Settings(data=tmp_path, vector_search=False, semantic_search=False)
    with TestClient(create_app(cfg, vision=LocalVision(None))) as c:
        args = {
            "message": "",
            "chat_model_id": "local",
            "image_model_id": "local",
            "search_mode": "off",
            "style": "cool",
        }
        response = c.post("/api/chat", files=upload(), data=args)
        assert response.status_code == 200, response.text[:400]
        turn = response.json()["turns"][-1]
        assert not turn["prompt"] and turn["attached"]
        job = turn["job"]
        assert job["state"] == "done"
        key = job["id"]
        with ZipFile(BytesIO(c.get(f"/api/jobs/{key}/download").content)) as archive:
            assert len(archive.namelist()) == 5
            raw = archive.read("设计方案.json").decode()
            assert "0脂肪" not in raw and "100元" not in raw
            plan = DesignPlan.model_validate_json(raw)
        assert plan.campaign == "snack" and plan.profile.name == "多彩花生"
        assert plan.brief.style == Style.COOL
        assert "粒粒香脆" in plan.shots[0].text.headline
        assert plan.shots[1].text is None
        assert plan.shots[2].text.headline == "一个都不想放过"
        assert not plan.source.particles and "袋内" not in plan.shots[-1].text.subtitle
        assert len(plan.checks) == 4
        assert all(check.source_match and not check.particles for check in plan.checks.values())
        base = f"/api/jobs/{key}"
        unchanged = c.get(base + "/files/white.jpg").content
        updated = c.patch(
            base + "/shots/feature", json={"headline": "新" * 16, "subtitle": "文" * 36}
        )
        assert (
            updated.status_code == 200
            and updated.json()["plan"]["shots"][2]["text"]["headline"] == "新" * 16
        )
        assert c.get(base + "/files/white.jpg").content == unchanged
        assert calls.count((560, 900)) == 1


def setup_snack(tmp_path, words, name=""):
    im = Image.open(BytesIO(upload()["image"][1])).convert("RGBA")
    profile, cut = LocalVision(None).analyze(tmp_path / "in.png", im, name)
    cut.save(tmp_path / "cutout.png")
    agent = DesignAgent(None, False, lambda _: words)
    plan = agent.plan(Brief(name=name, auto_style=True), profile, im)
    evidence = prepare_copy(plan, tmp_path, agent.package_reader)
    bind_source(plan, tmp_path, im)
    return plan, evidence, cut


def test_grounded_unknown_and_explicit_copy(tmp_path):
    for words in ("保湿乳 配料 花生", "花生味饮料", "包装上没有可用品名"):
        p, evidence, _ = setup_snack(tmp_path, words)
        plan_campaign(p, evidence)
        assert not p.campaign
    p, evidence, cut = setup_snack(tmp_path, "多彩花生 粒粒香脆", "原味饼干")
    plan_campaign(p, evidence)
    assert p.campaign and p.profile.name == "原味饼干"
    assert all("脆" not in str(s.text) for s in p.shots)
    apply_direction(p, Direction(headline="我的下午茶", subtitle=""))
    apply_direction(p, Direction(target="detail", hide_text=True))
    assert p.shots[0].text == Copy(headline="我的下午茶")
    assert p.shots[3].text is None
    for shot in p.shots:
        assert compose(tmp_path, p, shot, cut).size == (1600, 1600)
        check = p.checks[shot.kind]
        assert check.contrast >= 4.5 if shot.text else check.contrast is None
    cut.putpixel((77, 80), (255, 0, 0, 255))
    with pytest.raises(StudioError, match="抠图已改变"):
        compose(tmp_path, p, p.shots[2], cut)


def test_minimal_request_and_unversioned_archive(tmp_path):
    p, evidence, _ = setup_snack(tmp_path, "多彩花生 粒粒香脆")
    assert p.profile.source == "本品包装识别"
    for text in ("只展示包装", "统一风格", "极简"):
        plan_campaign(p, evidence, text)
        assert p.campaign is None
    assert DesignPlan.model_validate_json(p.model_dump_json(exclude={"campaign"})).campaign is None
