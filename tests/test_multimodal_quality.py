from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.application.evaluation.commercial import review_exports, review_pixels
from app.application.retrieval.shape_evidence import LABELS, OWNERS, resolve_parts, silhouette
from app.domain.design.models import Brief, Copy, Kind, Shot


def decide(
    base, target, *, explicit="", reading="", supported=True, gap=0.04, crop=None, grouped=False
):
    near = np.linspace(0.9, 0.7, 9)
    labels = np.full(len(near), LABELS.index(target if supported else "运动鞋"))
    if grouped:
        labels[:5] = LABELS.index(base)
    broad = np.zeros(len(LABELS))
    broad[[LABELS.index(c) for c in ("手机壳", "键盘", "鼠标", "香水")]] = 1
    scores = np.full(len(OWNERS), 0.25)
    scores[OWNERS.index(target)] += 0.05
    scores[OWNERS.index("鼠标")] += 0.05 - gap
    return resolve_parts(
        base,
        explicit,
        reading,
        near,
        labels,
        broad,
        scores,
        np.full_like(scores, 0.19),
        Image.new("RGBA", (64, 80), "blue"),
        crop,
    )


@pytest.mark.parametrize("base,target", [("水瓶", "音箱"), ("唇妆", "彩妆")])
def test_parts_require_support_and_respect_user(base, target):
    assert decide(base, target) == target
    assert not decide(base, target, explicit=base)
    assert not decide(base, target, supported=False)
    assert not decide(base, target, gap=0.001)


def test_ambiguous_cosmetics_and_electronics():
    assert not decide("护肤品", "彩妆", grouped=True)
    assert decide("护肤品", "彩妆", grouped=True, crop=[0, 0, 0, 0, 0.18, 0.20, 0.30]) == "彩妆"
    assert decide("鼠标", "音箱", gap=0.002, crop=[0.31, 0.32, 0.22, 0, 0, 0, 0]) == ""
    assert not decide(
        "鼠标", "音箱", gap=0.002, crop=[0.31, 0.24, 0.22, 0, 0, 0, 0], explicit="鼠标"
    )


def test_headphone_geometry():
    img = Image.new("RGBA", (80, 80))
    draw = ImageDraw.Draw(img)
    draw.rectangle((25, 0, 79, 68), fill="black")
    draw.rectangle((0, 65, 35, 71), fill="black")
    assert silhouette(img) == "mic"
    assert silhouette(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)) == "mic"
    draw.rectangle((11, 65, 13, 71), fill=(0, 0, 0, 0))
    assert silhouette(img) == "mic"
    assert not silhouette(Image.new("RGBA", (80, 80), "black"))


def test_ocr_not_generic_marketing():
    assert decide("头戴式耳机", "游戏耳机", reading="电竞耳机") == "游戏耳机"
    assert not decide("头戴式耳机", "游戏耳机", gap=0, reading="升级 好音质 游戏推荐")


def test_commercial_measures_final_pixels_and_copy(tmp_path):
    white = Image.new("RGB", (1600, 1600), "white")
    ImageDraw.Draw(white).rectangle((450, 120, 1150, 1480), fill="black")
    white.save(tmp_path / "white.jpg")
    for k in ("scene", "feature", "detail"):
        white.save(tmp_path / f"{k}.jpg")
    plan = SimpleNamespace(
        brief=Brief(),
        checks={},
        shots=[Shot(kind=Kind.SCENE, label="海报", text=Copy(headline="续航40小时"))],
    )
    review_exports(tmp_path, plan)
    assert plan.commercial.flags == ["set.repeated"]
    assert plan.commercial.layout_flags == ["scene.claim"]
    plan.brief.selling_points = "续航40小时"
    review_exports(tmp_path, plan)
    assert not plan.commercial.layout_flags
    Image.new("RGB", (1600, 1600), "red").save(tmp_path / "white.jpg")
    assert "white.border" in review_pixels(tmp_path).flags
