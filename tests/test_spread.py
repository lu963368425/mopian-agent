"""第九阶段。使用隔离的测试图片，不请求外部模型或访问用户图库。"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.design.art_direction import art_direct
from app.application.design.creative import direct
from app.application.design.spread import solve
from app.application.product.materials import prepare_materials
from app.application.product.product_source import bind_source
from app.application.product.takes import inventory
from app.domain.design.art import Production
from app.domain.design.models import Brief, DesignPlan, Kind, Profile, StudioError
from app.infrastructure.composition.plating import pack
from app.infrastructure.llm.art_provider import _layout, _story
from app.infrastructure.rendering.campaign import pack_position
from app.infrastructure.rendering.edition import select_layout
from app.infrastructure.rendering.studio import concepts


def setup_plan(folder, request="", with_food=False, provider=None):
    im = Image.new("RGBA", (410, 730), "orange")
    ImageDraw.Draw(im).rectangle((90, 122, 320, 241), "white")
    im.save(folder / "cutout.png")
    profile = Profile(
        name="多彩花生",
        category="小零食",
        source="测试",
        method="样例",
        color="橙色",
        original_size=im.size,
    )
    p = DesignAgent(None, False).compose(Brief(name=profile.name, auto_style=True), profile, None)
    bind_source(p, folder, im)
    p.production = Production(edition=9, props=True)
    p.campaign = "snack"
    if with_food:
        # 彩色几何块只用于测试排版与来源校验。
        labels = Image.new("RGBA", (670, 230))
        d = ImageDraw.Draw(labels)
        for i in range(4):
            x = 20 + i * 158
            d.ellipse((x, 40, x + 128, 170), fill="#a0522d")
            d.ellipse((x + 23, 61, x + 102, 112 + i * 7), fill="#fedcba")
        prepare_materials(
            p, folder, {"loose": labels}, NS(matches_particle=lambda *_: True), None, request
        )
    p.production.takes = inventory(folder, p)
    if provider:
        p.brief.mode = "model"
    direct(p, folder, provider, request, lambda *_: None)
    art_direct(p, request)
    return p, im


def test_independent_frames_and_fallback(tmp_path):
    raw = {
        "family": "snack",
        "prop": "boat",
        "scene": {"anchor": "right", "focus": "feature", "flow": "column", "scale": 85},
        "feature": {
            "anchor": "left",
            "focus": "name",
            "flow": "diagonal",
            "scale": 125,
            "copy": "外部文案",
        },
        "detail": {"anchor": "left", "focus": "detail", "flow": "orbit"},
    }
    base = {
        "reference": 1,
        "height": 88,
        "anchor": "right",
        "light": "warm",
        "typography": "stack",
        "foreground": "empty",
        "emphasis": "name",
    }
    advice = _layout(dict(base, story=raw))
    assert advice.story.recovered_roles == ["feature"]
    assert "外部文案" not in advice.model_dump_json()
    provider = NS(can_analyze_art=True, plan_story=lambda *_a, **_k: _story(raw))
    plan, im = setup_plan(tmp_path, provider=provider)
    story = plan.creative.story
    assert plan.creative.source == "vision" and story.prop == "none"
    assert story.scene.scale == 85 and story.detail.flow == "orbit"
    assert next(concepts(plan, Kind.SCENE, im))[1].scale == 85
    assert story.feature.stage and 70 <= story.feature.scale <= 94
    assert not _layout(dict(base, story={"unknown": "text"})).story
    with pytest.raises(ValueError):
        _story(dict(raw, recovered_roles=[]))
    for shot in (plan.shots[0], plan.shots[-1]):
        check = solve(plan, shot, getattr(story, shot.kind).model_copy(), 0, im)
        assert check and check.flow == getattr(story, shot.kind).flow


@pytest.mark.parametrize("prop", ["餐盘", "纸船"])
def test_genuine_plating_and_revision(tmp_path, prop):
    plan, im = setup_plan(tmp_path, prop, True)
    page = plan.shots[0]
    frame = plan.creative.story.scene
    composition = solve(plan, page, frame, 0, im)
    assert composition.serving == ("boat" if prop == "纸船" else "plate")
    assert composition.tray and not composition.indices
    canvas = select_layout(tmp_path, plan, page, im)
    check = plan.checks[page.kind]
    assert check.particles == 4 and check.source_match and check.take_ids == [0, 1, 2, 3, 4]
    saved = DesignPlan.model_validate_json(plan.model_dump_json())
    assert canvas.tobytes() == select_layout(tmp_path, saved, saved.shots[0], im).tobytes()
    im.save(tmp_path / "material-loose.png")
    with pytest.raises(StudioError, match="附图已变化"):
        select_layout(tmp_path, plan, page, im)


@pytest.mark.parametrize("boat", [True, False])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_food_keeps_unique_real_pixels(count, boat):
    tiles = [
        Image.new("RGBA", (161 - 13 * i, 118 + 15 * i), (180 + i, 135, 0, 255))
        for i in range(count)
    ]
    box = (245, 928, 833, 1396)
    rows = pack(tiles, box, boat=boat)
    assert len(rows) == count
    assert {t.getpixel((0, 0))[0] for t, _ in rows} == set(range(180, 180 + count))
    mask = np.zeros((1600, 1600), dtype=bool)
    for tile, (x, y, r, b) in rows:
        assert 245 <= x < r <= 833 and 928 <= y < b <= 1396
        assert not mask[y:b, x:r].any()
        mask[y:b, x:r] = True


def test_multiple_ratios_user_anchor_and_redraw(tmp_path):
    plan, im = setup_plan(tmp_path, "主体靠右")
    frames = plan.creative.story
    feature = plan.shots[2]
    # 固定原基线的四字标题，避免文案择优改变分栏搜索的输入。
    feature.text.headline = "日常好物"
    assert not any(t.use == "whole" for t in plan.production.takes)
    shapes = set()
    for width in (310, 440, 570, 690, 780):
        frame = frames.feature.model_copy()
        page = solve(plan, feature, frame, 0, NS(width=width, height=1000))
        assert page and frame.anchor == "right" and page.serving == "none"
        assert page.product[0] > page.heading[2]
        shapes.add(page.product)
    assert len(shapes) > 2
    plan.production.locked_anchor = None
    frame = frames.detail.model_copy()
    page = solve(plan, plan.shots[-1], frame, 0, NS(width=800, height=320))
    assert page.flow == "band" and page.windows[0][1] > page.product[3]
    select_layout(tmp_path, plan, feature, im)
    bounds = plan.checks[Kind.FEATURE].bounds
    feature.text.headline = "另一句新文案"
    select_layout(tmp_path, plan, feature, im)
    assert plan.checks[Kind.FEATURE].bounds == bounds
    plan.production.mood = "quiet"
    assert solve(plan, feature, frame, 0, im) is None


def test_long_headline_keeps_fitted_products_clear_of_copy(tmp_path):
    plan, _ = setup_plan(tmp_path, "主体靠右")
    feature = plan.shots[2]
    feature.text.headline = "嘴馋别等到下班"
    placements = set()
    for width in (310, 440, 570, 690, 780):
        frame = plan.creative.story.feature.model_copy()
        subject = Image.new("RGBA", (width, 1000), "orange")
        page = solve(plan, feature, frame, 0, subject)
        assert page and frame.anchor == "right" and page.serving == "none"
        # 长标题会限制分栏宽度，核对旋转、等比缩放后的商品实际占位。
        tilted = subject.rotate(page.angle, expand=True, resample=Image.Resampling.BICUBIC)
        bounds = pack_position(tilted.crop(tilted.getchannel("A").getbbox()), page.product)
        left, top, right, bottom = bounds
        assert max(page.heading[2], page.caption[2]) < left < right <= 1600
        assert 0 <= top < bottom <= 1600
        placements.add(bounds)
    assert len(placements) == 5
