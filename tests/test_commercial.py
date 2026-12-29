"""第六阶段原图合成、审美与排版回归测试。"""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.art_direction import art_direct, treatment
from app.application.design.creative import direct
from app.application.product.product_source import bind_source
from app.domain.design.art import Production
from app.domain.design.models import Brief, Profile
from app.infrastructure.rendering import aesthetic, typography
from app.infrastructure.rendering.commercial import split_at
from app.infrastructure.rendering.compositor import PillowCompositor


def setup_plan(folder):
    img = Image.new("RGBA", (200, 390), "#af6027")
    img.save(folder / "cutout.png")
    profile = Profile(
        name="水杯",
        category="水杯",
        source="实拍",
        color="暖棕色",
        method="fixture",
        original_size=img.size,
    )
    plan = DesignAgent(None, False).compose(Brief(name=profile.name), profile, None)
    bind_source(plan, folder, img)
    direct(plan, folder, None, "", lambda *_: None)
    plan.production = Production(edition=6, strategy="studio")
    return plan


def test_independent_head_integrity(tmp_path, monkeypatch):
    path = aesthetic.ASSETS / "aesthetic/sa_0_4_vit_b_32_linear.f32"
    head = aesthetic.read_head(path)
    assert head.shape == (513,)
    bad = tmp_path / "head"
    payload = bytearray(path.read_bytes())
    payload[0] ^= 1
    bad.write_bytes(payload)
    with pytest.raises(ValueError):
        aesthetic.read_head(bad)
    monkeypatch.setattr(
        aesthetic,
        "local_encoder",
        lambda: SimpleNamespace(images=lambda images: np.eye(1, 512, dtype="f")),
    )
    assert aesthetic.AestheticJudge().predict(Image.new("RGB", (32, 32))) == pytest.approx(
        float(head[0] + head[-1]), abs=0.0001
    )
    monkeypatch.setattr(aesthetic, "ASSETS", tmp_path)
    judge = aesthetic.AestheticJudge()
    assert judge.predict(None) is None and judge.disabled


@pytest.mark.parametrize("fallback", [True, False])
def test_entire_group_and_replay(tmp_path, fallback):
    p = setup_plan(tmp_path)
    values = iter([2.0, 9.0, None if fallback else 3.0])
    renderer = PillowCompositor(SimpleNamespace(predict=lambda _: next(values)))
    shot = p.shots[0]
    renderer.render(tmp_path, p, shot)
    rows = p.production.candidates[shot.kind]
    assert len({row.treatment.material for row in rows}) == 3
    assert all(r.font_name and r.layout_score is not None for r in rows)
    if fallback:
        assert not p.production.judge and all(
            r.aesthetic is None and r.score == r.layout_score for r in rows
        )
    else:
        assert p.production.judge == aesthetic.MODEL and rows[0].variant == 1
        assert rows[0].score == round(rows[0].layout_score * 0.78 + 22, 2)
    chosen = (tmp_path / "scene.jpg").read_bytes()
    renderer.render(tmp_path, p, shot)
    assert chosen == (tmp_path / "scene.jpg").read_bytes()
    assert p.checks[shot.kind].source_match
    renderer.render(tmp_path, p, p.shots[1])
    assert "white" not in p.production.candidates


def test_type_and_direction(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_FONT", raising=False)
    assert split_at("一个都不想放过") == 3
    assert split_at("一口咔嚓粒粒香脆") == 4
    assert split_at("小零食") == 0
    for label in ("heavy", "book", "display", "brush"):
        face, name = typography.choose(label, "多彩花生")
        assert name == typography.FONTS[label][2] and face(80).getbbox("花")[2] > 15
    monkeypatch.setattr(typography, "ROOT", tmp_path)
    assert typography.choose("brush", "花")[1] == "系统字体"
    plan = setup_plan(tmp_path)
    for prompt, expected in [("做一张复古海报", "pop"), ("科技感", "prism"), ("极简", "quiet")]:
        art_direct(plan, prompt)
        frame = plan.creative.story.scene
        art = treatment(plan, plan.shots[0], frame, 0)
        assert art.mood == expected
        if expected == "quiet":
            assert art.accent == "none" and art.frame == "none"


def test_respect_art_direction(tmp_path):
    plan = setup_plan(tmp_path)
    plan.campaign = "snack"
    story = plan.creative.story
    story.scene.anchor = "left"
    art_direct(plan, "商品居左，大标题")
    assert story.scene.anchor == "left"
    assert treatment(plan, plan.shots[0], story.scene, 1).face == "heavy"
    plan.creative.source = "vision"
    story.detail.anchor = "right"
    art_direct(plan, "来一套手写风")
    assert story.detail.anchor == "right"
    assert treatment(plan, plan.shots[3], story.detail, 1).face == "brush"
