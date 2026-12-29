"""第十二阶段。用合成色块检查光照、遮挡、来源和旧版回放。"""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_particles import SHAPE, Classifier, sample
from test_spread import setup_plan
from test_tabletop import concept, partial

from app.application.design.shoot import commission
from app.application.product.particles import evaluate, extract
from app.application.product.serving import rim_glare, visible_arcs
from app.domain.design.art import SceneFusion
from app.domain.design.models import DesignPlan, StudioError
from app.infrastructure.composition.food_stage import still
from app.infrastructure.composition.rim import lip
from app.infrastructure.lighting.table_light import illuminate_food, sample_table, verify_exposure
from app.infrastructure.rendering.edition import select_layout
from app.infrastructure.rendering.layout import UnsafeLayout, verify_layers


def props(boat=False, key="left", surface="stone", backlit=False):
    canvas = Image.new("RGB", (1100, 900), "#eed3b7")
    plan = NS(
        tray=(120, 230, 740, 640),
        product=(830, 55, 1040, 670),
        layout="daylight",
        serving="boat" if boat else "plate",
    )
    report = SceneFusion(key=key, surface=surface, elevation=11)
    light = sample_table(
        canvas, plan, report, NS(surface=surface, modifier="strip", backlit=backlit)
    )
    return canvas, plan, report, light


def tile(i):
    photo = Image.new("RGBA", (200, 200))
    draw = ImageDraw.Draw(photo)
    draw.ellipse((0, 0, 199, 199), fill=(220 - 26 * i, 82 + i * 37, 36 + 5 * i))
    draw.ellipse((76, 19, 98, 55), fill=(245, 172, 115))
    return photo


@pytest.mark.parametrize("boat", [True, False])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_stack_and_pixel_ownership(boat, count):
    bg, c, report, light = props(boat)
    originals = [tile(i).crop((0, 0, 200, 139)) for i in range(count)]
    before = [obj.tobytes() for obj in originals]
    layers = still(bg, c, originals, report, light, partial=True)
    assert verify_layers(bg, layers) > 6000 * count
    assert len(layers) == report.table.count == count
    assert report.table.tiers == (2 if count >= 3 else 1)
    assert report.table.material == ("paper" if boat else "glaze")
    assert [obj.tobytes() for obj in originals] == before
    occupied = np.zeros((bg.height, bg.width), dtype=bool)
    x, _, r, b = c.tray
    top = b - round((r - x) * (452 if boat else 462) / 1516)
    for (l, t, u, v), _, alpha in layers:
        yy, xx = np.nonzero(np.asarray(alpha))
        assert not occupied[yy + t, xx + l].any()
        occupied[yy + t, xx + l] = True
        edge = top + np.floor((r - x) * lip((xx + l - x) / (r - x), boat))
        assert np.all(yy + t < edge)
        assert yy.max() < v - t - 1
    assert bg.crop(c.product).getcolors() == [(210 * 615, (238, 211, 183))]
    yy, xx = np.nonzero(occupied)
    bg.putpixel((int(xx[0]), int(yy[0])), (0, 0, 0))
    with pytest.raises(UnsafeLayout):
        verify_layers(bg, layers)


def test_exposure_is_scalar_and_contact_is_darker():
    _, _, _, light = props()
    src = Image.new("RGBA", (128, 90), (200, 150, 75, 179))
    distance = np.arange(90, 0, -1)[:, None]
    a = np.asarray(illuminate_food(src, distance, 0, light, 128))
    b = np.asarray(illuminate_food(src, distance, 0, replace(light, direction=-1), 128))
    assert np.array_equal(a, b[:, ::-1])
    assert np.all(a[:, :, 3] == 179)
    assert a[-1, 64, 0] < a[24, 64, 0]
    assert np.all(np.abs(a[:, :, 1].astype(float) - a[:, :, 2] * 2) <= 1)
    assert 148 <= a[:, :, 0].min() <= a[:, :, 0].max() <= 211
    shaded = np.asarray(illuminate_food(src, distance, 0.95, light, 128))
    assert shaded[:, :, 0].mean() < a[:, :, 0].mean()
    paper = np.asarray(illuminate_food(src, distance, 0, replace(light, paper=True), 128))
    assert paper[-8:, :, 0].mean() > a[-8:, :, 0].mean()


def test_surface_projection_and_backlight():
    def render(key="left", surface="stone", backlit=False):
        bg, c, report, light = props(False, key, surface, backlit)
        still(bg, c, [tile(0)], report, light, partial=False)
        assert report.table.contact > 120 and report.table.ambient == (238, 211, 183)
        return np.asarray(bg.convert("L"), dtype="f"), report.table

    left, stone = render()
    right, _ = render("right")
    back, glass = render(surface="glass", backlit=True)
    _, paper = render(surface="paper")
    assert glass.reflection > stone.reflection > paper.reflection and glass.backlit
    assert left[580:630, 705:780].mean() < right[580:630, 705:780].mean()
    assert left[650:700, 260:600].mean() > back[650:700, 260:600].mean()


def test_color_or_mask_change_blocked_despite_brightness_limits():
    src = Image.new("RGBA", (10, 10), (255, 170, 0, 255))
    lit = Image.new("RGBA", (10, 10), (255, 177, 0, 255))
    verify_exposure(src, lit)
    for tampered in [
        (255, 177, 0, 230),
        (255, 177, 1, 255),
        (210, 175, 0, 255),
        (155, 103, 0, 255),
    ]:
        lit.putpixel((5, 5), tampered)
        with pytest.raises(StudioError):
            verify_exposure(src, lit)


def test_glare_trimming_never_expands_mask():
    original = tile(0)
    rgb = np.array(original)
    rgb[:26, :, :3] = [173, 159, 151]
    src = Image.fromarray(rgb)
    after = rim_glare(src, src.getchannel("A").getbbox(), 0)
    assert after is not None
    actual = np.asarray(after)
    assert np.all(actual[:, :, 3] <= rgb[:, :, 3])
    assert np.all(actual[:22, :, 3] == 0)
    assert np.array_equal(actual[:, :, :3], rgb[:, :, :3])


def test_expansion_only_after_two_food_checks_and_no_lettering():
    scene, first = sample(True)
    other = replace(first, box=(300, 166, 458, 356), point=(365, 248))
    scene.paste("#c36f17", other.box)
    scene.paste("#f1ce4a", (343, 166, 458, 356))
    scene.paste("#180701", (432, 166, 458, 356))

    def check(classifier, reader=None, layered=True):
        return evaluate(scene, [first, other], classifier, SHAPE, reader, layered=layered)

    assert check(Classifier(), layered=False)[1].status == "reject"
    rows = check(Classifier())
    assert rows[1].trimmed and rows[1].status == "detail"
    assert rows[1].box[2] <= 432
    assert extract(scene, rows[1], raw=True).getchannel("A").getbbox()
    for bad in (0, 1):

        def scores(images, _, bad=bad):
            return [
                (0.28, 0.01 if len(images) > 1 and i == bad else 0.03) for i in range(len(images))
            ]

        assert check(NS(particle_scores=scores))[1].status == "reject"
    assert check(Classifier(), lambda im: "label" if im.width < 150 else "")[1].status == "reject"


def test_old_and_new_replay(tmp_path):
    p, im = partial(tmp_path)
    shot = p.shots[0]
    select_layout(tmp_path, p, shot, im)
    assert p.checks["scene"].fusion.table is None
    p.creative.options.clear()
    p.production.candidates.clear()
    p.production.edition = 12
    first = select_layout(tmp_path, p, shot, im)
    assert p.checks["scene"].fusion.table.count == 1
    copy = DesignPlan.model_validate_json(p.model_dump_json())
    assert first.tobytes() == select_layout(tmp_path, copy, copy.shots[0], im).tobytes()
    with pytest.raises(StudioError, match="重复"):
        visible_arcs(p, im, [1, 1])


def test_whole_portions_never_take_bag_fragments(tmp_path):
    p, im = setup_plan(tmp_path, "右侧光 逆光 玻璃", True)
    p.production.edition = 12
    p.production.shoot = commission(p, "右侧光 逆光 玻璃")
    assert not concept(p, im).rim_ids
    select_layout(tmp_path, p, p.shots[0], im)
    check = p.checks["scene"]
    assert check.source_match and check.particles == 4
    assert check.fusion.key == "right" and check.fusion.table.backlit
    assert len(set(check.take_ids)) == 5


def test_short_or_missing_area_fails_closed():
    bg, c, report, light = props()
    c.tray = (120, 610, 740, 640)
    with pytest.raises(UnsafeLayout):
        still(bg, c, [tile(0)], report, light, partial=True)
    assert report.table is None and bg.getcolors() == [(bg.width * bg.height, (238, 211, 183))]
