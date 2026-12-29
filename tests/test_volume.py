"""商品级透视、素材授权边界、创意几何和旧作品回放。"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.design.art_direction import art_direct
from app.application.design.compositions import arrange
from app.application.design.creative import direct
from app.application.product.particles import encode_mask, extract, fingerprint
from app.application.product.product_source import bind_source, digest
from app.application.product.takes import inventory, open_take, preview
from app.domain.design.art import Material, Particle, Production, SceneFusion
from app.domain.design.models import Brief, DesignPlan, Kind, Profile, StudioError
from app.infrastructure.composition.turntable import platform, stage_product
from app.infrastructure.rendering.edition import select_layout
from app.infrastructure.rendering.layout import verify_layers


def prepared(folder, request=""):
    original = Image.new("RGBA", (402, 696), "orange")
    ImageDraw.Draw(original).ellipse((30, 61, 259, 302), fill="red")
    original.save(folder / "cutout.png")
    profile = Profile(
        name="水杯",
        category="水杯",
        source="sample",
        color="暖棕色",
        method="test",
        original_size=original.size,
    )
    plan = DesignAgent(None, False).compose(Brief(name=profile.name), profile, None)
    bind_source(plan, folder, original)
    plan.production = Production(edition=8, props=True)
    direct(plan, folder, None, request, lambda *_: None)
    art_direct(plan, request)
    plan.production.takes = inventory(folder, plan)
    return plan, original


def test_material_integrity_and_selection(tmp_path):
    p, img = prepared(tmp_path)
    extra = Image.new("RGBA", (320, 250), "#f37133")
    extra.save(tmp_path / "material-detail.png")
    p.materials.append(
        Material(
            role="detail",
            original_digest=digest(extra),
            digest=digest(extra),
            note="",
            accepted=True,
        )
    )
    p.production.takes = inventory(tmp_path, p)
    assert p.production.takes[1].source == "detail"
    assert preview(tmp_path, p, 1).startswith(b"\xff\xd8")
    page = arrange(p, p.shots[-1], p.creative.story.detail, 0, img)
    assert page.indices[0] == 1 and len(set(page.indices)) == 2
    with pytest.raises(StudioError):
        open_take(tmp_path, p, img, -1)
    extra.putpixel((0, 0), (0, 0, 0, 0))
    extra.save(tmp_path / "material-detail.png")
    with pytest.raises(StudioError):
        open_take(tmp_path, p, img, 1)
    p.production.takes[0].box = (0, 0, 1, 1)
    with pytest.raises(StudioError):
        open_take(tmp_path, p, img, 0)


def test_segmented_whole_preview_uses_verified_mask(tmp_path):
    p, img = prepared(tmp_path)
    mask = Image.new("L", (100, 100))
    ImageDraw.Draw(mask).ellipse((1, 1, 98, 98), fill=255)
    part = Particle(
        box=(40, 60, 140, 160),
        point=(90, 110),
        origin="grid",
        iou=0.98,
        stability=0.97,
        status="whole",
        mask=encode_mask(mask),
    )
    part.rgb_sha256 = fingerprint(extract(img, part))
    p.source.instances = [part]
    p.source.particles = [part.box]
    p.production.takes = inventory(tmp_path, p)
    tile = open_take(tmp_path, p, img, 1)
    assert tile.getchannel("A").tobytes() == mask.tobytes()
    p.source.instances[0].status = "reject"
    with pytest.raises(StudioError, match="缺少完整颗粒"):
        preview(tmp_path, p, 1)


@pytest.mark.parametrize("kind", [Kind.FEATURE, Kind.DETAIL])
def test_geometry_and_replay(tmp_path, kind):
    p, img = prepared(tmp_path)
    shot = next(s for s in p.shots if s.kind == kind)
    canvas = select_layout(tmp_path, p, shot, img)
    choices = p.production.candidates[kind]
    assert len({c.treatment.composition.layout for c in choices}) >= 2
    check = p.checks[kind]
    assert check.take_ids[0] == 0 and check.checked_pixels > 0 and check.contrast >= 4.5
    assert check.fusion.projection == "透视圆台" and check.source_match
    restored = DesignPlan.model_validate_json(p.model_dump_json())
    result = select_layout(tmp_path, restored, shot, img)
    assert result.tobytes() == canvas.tobytes()
    assert check == restored.checks[kind]
    shot.text.headline = "调整后的文案"
    select_layout(tmp_path, p, shot, img)
    assert p.checks[kind].bounds == check.bounds


@pytest.mark.parametrize(
    "request_text,side", [("主体靠右", "right"), ("商品居中", "center"), ("包装放在左边", "left")]
)
def test_explicit_direction_and_restore_old_editions(tmp_path, request_text, side):
    p, img = prepared(tmp_path, request_text)
    for i in range(3):
        frame = p.creative.story.feature.model_copy()
        layout = arrange(p, p.shots[2], frame, i, img)
        assert frame.anchor == side and layout
    p.production.edition = 7
    assert not arrange(p, p.shots[2], frame, 0, img)


def test_horizontal_pack_and_minimal(tmp_path):
    plan, _ = prepared(tmp_path)
    page = arrange(plan, plan.shots[-1], plan.creative.story.detail, 0, NS(width=700, height=270))
    assert page.product[3] < page.windows[0][1]
    plan.production.mood = "quiet"
    assert not arrange(
        plan, plan.shots[-1], plan.creative.story.detail, 0, NS(width=700, height=270)
    )


@pytest.mark.parametrize("angle", [11, 19])
def test_receiver_excludes_front_face_and_keeps_logo(angle):
    plane = Image.new("RGB", (1600, 1600), "#fffedd")
    img = plane.copy()
    bg = NS(key="left", surface="stone", props=[], elevation=angle)
    bounds = (600, 648, 1000, 1320)
    mask = platform(plane, bounds, bg, "#f79d23")
    assert mask.getpixel((800, 1320)) == 255 and mask.getpixel((800, 1440)) == 0
    subject = Image.new("RGBA", (400, 672), "#e1891d")
    report = SceneFusion(key="left", surface="stone", elevation=angle)
    obj, layer = stage_product(img, subject, bounds, report, "#f79d23")
    assert obj.tobytes() == subject.tobytes() and verify_layers(img, [layer]) == 400 * 672
    assert not np.array_equal(np.asarray(plane)[1320], np.asarray(img)[1320])
    assert np.array_equal(np.asarray(plane)[1440], np.asarray(img)[1440])
