"""第十一阶段。几何夹具验证露出区、图层及单图归档，不请求模型服务。"""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image
from test_particles import SHAPE, Classifier, sample
from test_spread import setup_plan

from app.application.design.compositions import arrange
from app.application.design.shoot import commission
from app.application.design.tabletop import compose_shot
from app.application.product.particles import evaluate
from app.application.product.product_source import digest
from app.application.product.serving import arc_score, rim_source, visible_arcs
from app.application.product.takes import inventory
from app.domain.design.models import DesignPlan, Kind, StudioError
from app.infrastructure.composition.rim import lip, rim_preview
from app.infrastructure.rendering.edition import select_layout
from app.infrastructure.rendering.layout import UnsafeLayout, verify_layers
from app.infrastructure.rendering.studio import sequence_fit


def partial(folder):
    p, _ = setup_plan(folder)
    im, obj = sample(True)
    im.save(folder / "cutout.png")
    p.production.edition = 11
    a = p.source
    a.food = True
    a.segmentation = "sam2.1-hiera-tiny"
    a.package = (0, 0, *im.size)
    a.cutout_sha256 = digest(im)
    a.instances = evaluate(im, [obj], Classifier(), SHAPE, None)
    a.particles = [row.box for row in a.instances if row.status == "detail"]
    p.production.takes = inventory(folder, p)
    p.production.shoot = commission(p, "")
    return p, im


def concept(p, im, k=Kind.SCENE):
    s = next(s for s in p.shots if s.kind == k)
    return arrange(p, s, getattr(p.creative.story, k).model_copy(), 0, im)


@pytest.mark.parametrize("dy,overlap", [(0, True), (150, False)])
def test_select_disjoint_real_pixels(dy, overlap):
    im, first = sample(True)
    second = replace(first, box=(198, 166 + dy, 356, 356 + dy), point=(272, 248 + dy), iou=0.92)
    im.paste("#a47534", second.box)
    im.paste("#edb419", (273, 166 + dy, 356, 356 + dy))
    rows = evaluate(im, [second, first], Classifier(), SHAPE, None)
    assert rows[1].status == "detail"
    if overlap:
        assert rows[0].status == "reject" and "重叠" in rows[0].reason
    else:
        assert rows[0].status == "detail"


def test_arcs_fail_closed(tmp_path):
    p, im = partial(tmp_path)
    a = p.source.instances[0]
    assert p.production.takes[1].rim and a.status == "detail"
    tile = visible_arcs(p, im, [1])[0]
    assert tile.width > tile.height and tile.convert("RGB").getcolors()
    a.margin = 0.003
    assert not rim_source(im, a)
    a.status = "reject"
    assert not rim_source(im, a)
    for shape in ((12, 12), (180, 200), (240, 133)):
        assert arc_score(np.ones(shape, bool)) == 0


@pytest.mark.parametrize("kind", [Kind.SCENE, Kind.FEATURE])
def test_rim_only_preserves_visible_pixels(tmp_path, kind):
    p, im = partial(tmp_path)
    c = concept(p, im, kind)
    assert c.rim_ids == [1] and c.serving == ("plate" if kind == Kind.SCENE else "boat")
    bg = Image.new("RGB", (1600, 1600), "white")
    report = NS(key="left", props=[])
    layers, ids = rim_preview(bg, tmp_path, p, im, c, report)
    assert ids == [1] and verify_layers(bg, layers) > 12000
    rect, _, alpha = layers[0]
    x, _, r, b = c.tray
    w = min(
        r - x,
        round(
            min(
                (r - x) * (0.73 if kind == Kind.FEATURE else 0.822),
                2.1 * visible_arcs(p, im, [1])[0].width,
            )
            * 1.69
        ),
    )
    top = b - round(w * (452 if kind == Kind.FEATURE else 462) / 1516)
    yy, xx = np.nonzero(np.asarray(alpha))
    edge = top + np.floor(
        w * lip((xx + rect[0] - round((x + r - w) / 2)) / w, kind == Kind.FEATURE)
    )
    assert np.all(yy + rect[1] < edge)
    bg.putpixel((int(xx[100] + rect[0]), int(yy[100] + rect[1])), (0, 0, 0))
    with pytest.raises(UnsafeLayout):
        verify_layers(bg, layers)


def test_modified_duplicate_and_unbound_rejected(tmp_path):
    p, im = partial(tmp_path)
    with pytest.raises(StudioError, match="重复"):
        visible_arcs(p, im, [1, 1])
    with pytest.raises(StudioError):
        visible_arcs(p, im, [0])
    im.putpixel((4, 4), (0, 0, 0, 255))
    with pytest.raises(StudioError, match="抠图"):
        visible_arcs(p, im, [1])
    im = Image.open(tmp_path / "cutout.png")
    p.production.takes[1].rim.digest = "changed"
    with pytest.raises(StudioError, match="不一致"):
        visible_arcs(p, im, [1])


@pytest.mark.parametrize(
    "situation", ["off", "review", "center", "wide", "quiet", "unified", "nonfood"]
)
def test_no_exposed_detail_without_vessel(tmp_path, situation):
    p, im = partial(tmp_path)
    config = p.production
    if situation == "off":
        config.props = False
    if situation == "review":
        config.omit_props.append("scene")
    if situation == "center":
        config.locked_anchor = "center"
    if situation == "wide":
        im = im.resize((950, 300))
    if situation == "quiet":
        config.mood = "quiet"
    if situation == "unified":
        config.unified = True
    if situation == "nonfood":
        p.source.food = False
    c = concept(p, im)
    assert not c or (not c.rim_ids and not c.tray)


def test_replay_and_missing_prop(tmp_path, monkeypatch):
    p, im = partial(tmp_path)
    s = p.shots[0]
    original = select_layout(tmp_path, p, s, im)
    saved = DesignPlan.model_validate_json(p.model_dump_json())
    assert original.tobytes() == select_layout(tmp_path, saved, saved.shots[0], im).tobytes()
    assert p.checks["scene"].take_ids == [0, 1]
    monkeypatch.setattr("app.infrastructure.composition.rim.asset", lambda *_: None)
    p.production.candidates.clear()
    p.creative.options.clear()
    select_layout(tmp_path, p, s, im)
    chosen = p.creative.options["scene"][0].treatment.composition
    assert not chosen or not chosen.rim_ids
    assert (
        not p.checks["scene"].fusion.props or "袋内局部实拍" not in p.checks["scene"].fusion.props
    )
    assert p.production.rejected["scene"] >= 1


def test_whole_not_treated_as_partial(tmp_path):
    p, im = setup_plan(tmp_path, "餐盘", True)
    p.production.edition = 11
    p.production.shoot = commission(p, "")
    p.production.fixed_dish = True
    c = concept(p, im, Kind.FEATURE)
    assert c.tray and c.serving == "plate" and not c.rim_ids
    select_layout(tmp_path, p, p.shots[2], im)
    assert p.checks["feature"].particles == 4


def test_geometry_not_name_controls_distance(tmp_path):
    p, im = partial(tmp_path)
    c = concept(p, im)
    p.production.candidates["scene"] = [NS(treatment=NS(composition=c))]
    d = concept(p, im, Kind.FEATURE)

    def measure(page):
        row = NS(metrics={}, score=80)
        sequence_fit(row, page, p, Kind.FEATURE, NS(particles=1))
        return row

    same = measure(c.model_copy(update={"scenery": "folio"}))
    changed = measure(d)
    assert same.metrics["sequence_distance"] == 0 and changed.score > same.score
    assert compose_shot(p, p.shots[1], p.creative.story.scene, 0, im) is None
