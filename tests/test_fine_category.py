import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.application.retrieval.design_quality import aesthetics
from app.application.retrieval.fine_category import KINDS, LABELS, conflict, keyword, refine
from app.application.retrieval.semantic_search import Gallery, Query, rank
from app.infrastructure.vision.reference_vision import read_package


def infer(category, reading="", explicit="", prompt="", visual="", aspect=1.5, neighbors=None):
    labels = np.array([LABELS.index(c) for c in (neighbors or [category] * 7)])
    scores = np.array([0.30 if k.name == visual else 0.20 for k in KINDS])
    return refine(
        explicit or category,
        explicit,
        prompt,
        reading,
        np.linspace(0.8, 0.65, len(labels)),
        labels,
        scores,
        aspect,
    )


@pytest.mark.parametrize(
    "base,words,want,kind",
    [
        ("护肤品", "long wear FOUNDATION", "彩妆", "底妆"),
        ("彩妆", "Vitamin C Serum 30ml", "护肤品", "精华"),
        ("香水", "补水修护乳液", "护肤品", "乳液"),
        ("香水", "单色腮 红", "彩妆", "腮红"),
        ("随行杯", "便携运动水杯 700ml", "水瓶", "运动水瓶"),
        ("水瓶", "咖啡杯 travel mug", "随行杯", "咖啡杯"),
        ("护肤品", "Eau de parfum", "香水", "香氛"),
    ],
)
def test_package_terms_disambiguate_family(base, words, want, kind):
    assert infer(base, words) == (want, kind, "包装用途词")


def test_conflicting_and_weak_evidence():
    assert infer("键盘", "foundation serum")[0] == "键盘"
    assert infer("护肤品", "补水保湿", "彩妆", "这是粉底液")[:2] == ("彩妆", "底妆")
    assert infer("水瓶", "Water bottle", "随行杯", "保温杯")[:2] == ("随行杯", "直身随行杯")
    assert infer("护肤品", "香水", "护肤品")[0] == "护肤品"
    assert infer("彩妆", "新款补水修护")[:2] == ("护肤品", "")
    assert (
        infer(
            "", "500 ml", neighbors=["水瓶", "随行杯"] * 3 + ["水瓶"], visual="保温瓶", aspect=3.0
        )[0]
        == "水瓶"
    )
    assert infer("", "500ml", neighbors=["香水"] * 3 + ["键盘"] * 4) == ("", "", "")
    assert keyword("清透粉底液").name == "底妆"
    assert conflict("彩妆", "草莓腮红色针织衫")
    assert not conflict("彩妆", "单色腮红")


def test_ocr_optional_and_design_style(tmp_path):
    image = Image.new("RGB", (160, 160), "beige")
    ImageDraw.Draw(image).ellipse((24, 20, 124, 124), fill="navy")
    assert read_package(tmp_path / "missing", image) == ""
    assert (
        0
        <= aesthetics(image, (13, 150, 0), -0.01, -0.04)
        < aesthetics(image, (2, 15, 0), -0.05, 0.04)
        <= 1
    )


def test_aesthetics_and_specificity_only_adjust_relevant_candidates():
    semantic = np.array([[0.75, 0.1], [0.75, 0.1], [0.15, 0.4]])
    cat = LABELS.index("护肤品")
    gallery = Gallery(
        [],
        semantic,
        np.full(3, cat),
        {},
        np.zeros((3, len(LABELS))),
        np.array([0.2, 0.7, 1]),
        np.array(["精华", "面霜", "精华"]),
    )
    q = Query(np.array([1.0, 0.0]), "护肤品", True, None, None, "精华")
    visual = np.array([0.8, 0.8, 0.95])
    assert rank(gallery, q, visual, design=True, strict=False)[0].tolist() == [1, 0]
    assert rank(gallery, q, visual, design=False, strict=False)[0].tolist() == [0, 1]


def test_mixed_neighbors_require_direct_packaging_evidence():
    nearest = ["水瓶", "护肤品", "音箱", "水瓶", "背包", "背包", "充电器"]
    assert infer("", "直饮杯", neighbors=nearest)[:2] == ("水瓶", "运动水瓶")
    assert infer("", "500ml", neighbors=nearest)[:2] == ("", "")
    assert infer("", "粉底液", neighbors=nearest)[:2] == ("", "")
    mixed = ["护肤品", "水瓶", "水瓶", "音箱", "背包", "水瓶", "充电器"]
    assert infer("", "运动水杯", neighbors=mixed)[:2] == ("水瓶", "运动水瓶")
