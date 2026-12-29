"""颗粒定位、实例筛选、来源校验及仅包装回退。测试只用合成色块与本机推理。"""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.application.product.particles import evaluate, identify, verified_tile
from app.application.product.product_source import bind_source
from app.domain.design.art import ProductSource
from app.domain.design.models import StudioError
from app.infrastructure.llm.art_provider import locate_particles
from app.infrastructure.rendering.layout import add_particles, verify_layers
from app.infrastructure.vision.sam2 import Instance, proposals

SHAPE = "彩色裹衣花生"


def sample(partial=False):
    tile = Image.new("RGBA", (158, 190 if partial else 158), "#b77a33")
    ImageDraw.Draw(tile).rectangle((62, 0, 156, 157), fill="#e4b569")
    mask = Image.new("L", tile.size)
    ImageDraw.Draw(mask).ellipse((1, 1, 193 if partial else 156, tile.height - 2), fill=255)
    im = Image.new("RGBA", (540, 960), "orange")
    im.paste(tile, (50, 166))
    box = (50, 166, 50 + tile.width, 166 + tile.height)
    return im, Instance(box, mask, 0.97, 0.98, (124, 248), "vision")


class Classifier:
    def particle_scores(self, images, expected):
        assert expected == SHAPE
        return [(0.27, 0.024) for im in images]

    def matches_particle(self, *_):
        return True


def source(im):
    return ProductSource(package=(0, 0, *im.size), cutout_sha256="test")


@pytest.mark.parametrize("partial", [False, True])
def test_snack_campaign_windows_reverify_source(tmp_path, partial):
    from app.application.agents.agent import DesignAgent
    from app.application.design.art import plan_campaign, prepare_copy
    from app.application.product.product_source import digest
    from app.domain.design.models import Brief, Kind, Profile
    from app.infrastructure.rendering.layout import compose

    im, item = sample(partial)
    profile = Profile(
        name="多彩花生",
        category="小零食",
        source="测试",
        method="测试",
        color="暖棕色",
        original_size=im.size,
    )
    plan = DesignAgent(None, False).compose(Brief(auto_style=True), profile, None)
    plan.source = proof = source(im)
    proof.food = True
    proof.cutout_sha256 = digest(im)
    segmenter = SimpleNamespace(installed=True, segment=lambda im, points: [item])
    identify(im, proof, SHAPE, segmenter, Classifier(), None, None, None)
    plan_campaign(plan, prepare_copy(plan))
    for shot in plan.shots:
        compose(tmp_path, plan, shot, im)
        assert plan.checks[shot.kind].source_match
    assert plan.checks[Kind.SCENE].particles == 1
    assert plan.checks[Kind.DETAIL].particles == int(partial)
    proof.instances[0].rgb_sha256 = "changed"
    with pytest.raises(StudioError, match="取样记录"):
        compose(tmp_path, plan, plan.shots[0], im)


@pytest.mark.parametrize("partial", [False, True])
def test_source_pixel_mask_roundtrip(partial):
    im, item = sample(partial)
    proof = source(im)
    segmenter = SimpleNamespace(installed=True, segment=lambda im, points: [item])
    identify(im, proof, SHAPE, segmenter, Classifier(), None, None, None)
    proof = ProductSource.model_validate_json(proof.model_dump_json())
    row = proof.instances[0]
    assert row.status == ("detail" if partial else "whole")
    tile = verified_tile(im, row)
    exact = im.crop(item.box)
    if partial:
        x, y, r = row.circle
        exact = exact.crop((x - r, y - r, x + r + 1, y + r + 1))
    assert exact.convert("RGB").tobytes() == tile.convert("RGB").tobytes()
    bg = Image.new("RGB", (1600, 1600))
    layers = add_particles(bg, im, proof, (700, 64, 1536, 1536))
    assert len(layers) == 1 and verify_layers(bg, layers) > 0
    if partial:
        row.circle = (3, 3, 72)
        with pytest.raises(StudioError, match="取景框"):
            verified_tile(im, row)
    row.mask = "broken"
    with pytest.raises(StudioError, match="轮廓"):
        add_particles(bg, im, proof, (700, 64, 1536, 1536))
    proof.instances = []
    with pytest.raises(StudioError):
        add_particles(bg, im, proof, (700, 64, 1536, 1536))


def test_reject_glare_text_and_weak_semantics():
    im, item = sample()

    def score():
        return evaluate(im, [item], Classifier(), SHAPE, None)[0]

    assert evaluate(im, [item], Classifier(), SHAPE, lambda im: "标签")[0].status == "reject"
    weak = SimpleNamespace(particle_scores=lambda *_: [(0.3, 0.001)])
    assert evaluate(im, [item], weak, SHAPE, None)[0].status == "reject"
    item.stability = 0.83
    assert score().status == "reject"
    item.stability = 0.98
    ImageDraw.Draw(im).rectangle((100, 210, 165, 240), fill="white")
    assert "白字" in score().reason


def test_no_network_for_package_only(tmp_path):
    im, _ = sample()
    im.save(tmp_path / "cutout.png")
    plan = SimpleNamespace(
        references=None,
        profile=SimpleNamespace(
            category="小零食",
            name="多彩花生",
            original_size=im.size,
            method="原图透明通道",
            source_bounds=None,
        ),
        brief=SimpleNamespace(name="多彩花生"),
        shots=[],
        source=None,
    )
    provider = SimpleNamespace(
        can_analyze_art=True, locate_particles=lambda *_: pytest.fail("联网")
    )
    bind_source(
        plan,
        tmp_path,
        im,
        Classifier(),
        "只展示包装",
        segmenter=SimpleNamespace(installed=True),
        provider=provider,
    )
    assert not plan.source.particles and not plan.source.locator


def test_missing_model_and_empty_results_are_safe():
    im, _ = sample()
    proof = source(im)
    service = SimpleNamespace(can_analyze_art=True, locate_particles=lambda *_: [])
    bad = SimpleNamespace(installed=True, segment=lambda *_: pytest.fail("不应分割"))
    identify(im, proof, SHAPE, bad, Classifier(), service, None, None)
    assert not proof.particles and proof.locator == "vision"

    def fail(*args):
        raise StudioError("unavailable")

    bad.segment = fail
    service.locate_particles = fail
    identify(im, proof, SHAPE, bad, Classifier(), service, None, None)
    assert proof.locator == "fallback" and "仅展示原包装" in proof.note


@pytest.mark.parametrize(
    "raw",
    [
        '{"points":[[999,0],[999,0]]}',
        '{"points":[[1000,100]]}',
        '{"points":[[true,1]]}',
        '{"points":[[1,2]],"image":"x"}',
        "[]",
        "{}",
    ],
)
def test_vision_can_only_supply_points(raw):
    provider = SimpleNamespace(
        cfg=SimpleNamespace(reference_model="glm-test", reference_key="", reference_url=""),
        request=lambda *args: {"choices": [{"message": {"content": raw}}]},
    )
    im, _ = sample()
    if "999" in raw:
        assert locate_particles(provider, im, SHAPE) == [(999, 0)]
    else:
        with pytest.raises(StudioError):
            locate_particles(provider, im, SHAPE)


def test_disconnected_or_unstable_prompts_are_discarded():
    values = np.full((1, 256, 256), -6.0, np.float32)
    values[:, 50:80, 50:80] = 7

    def detect():
        return list(proposals([0.96], values, (250, 250), (1024, 1024)))

    assert len(detect()) == 1
    values[:, 10:20, 10:20] = 6
    assert not detect()
    values[:, 10:20, 10:20] = -6
    values[:, 50:80, 50:80] = 0.1
    assert not detect()
