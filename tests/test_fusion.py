"""第七阶段，离线测试。"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from app.application.design.art import stage_prompt
from app.application.evaluation.set_review import review_set
from app.domain.design.art import Production, SceneFusion, VisualVerdict
from app.domain.design.models import SIZE, Kind, Style
from app.infrastructure.composition import fusion
from app.infrastructure.rendering import aesthetic
from app.infrastructure.rendering.layout import UnsafeLayout, verify_layers
from scripts.train_ad_ranker import fit, pairwise, partition


def backdrop():
    return Image.new("RGB", (SIZE, SIZE), "#ebe1d2")


def test_auto_food_scene_respects_requested_lighting_and_surface():
    plan = NS(
        production=Production(edition=7, props=True),
        references=None,
        creative=None,
        source=NS(food=True),
        brief=NS(style=Style.WARM, auto_style=True),
    )
    assert "without steps or podiums" in stage_prompt(plan, "")
    assert "glossy glass" in stage_prompt(plan, "玻璃台面")
    assert "bright backlight" in stage_prompt(plan, "逆光")
    plan.production.props = False
    assert "without steps or podiums" not in stage_prompt(plan, "")


@pytest.mark.parametrize("key", ["left", "right"])
def test_glass_projection_and_alpha_contact(key):
    plate = backdrop()
    original = Image.new("RGBA", (400, 500))
    d = ImageDraw.Draw(original)
    d.rectangle((5, 0, 394, 349), "#C72B12")
    d.rectangle((40, 300, 89, 499), "#992211")
    d.rectangle((310, 300, 359, 499), "#892211")
    d.rectangle((90, 0, 99, 60), (100, 120, 10, 144))
    bounds = (600, 830, 1000, 1330)
    info = SceneFusion(key=key, surface="glass", elevation=11)
    obj, layer = fusion.grounded(plate, original, bounds, info)
    assert obj.tobytes() == original.tobytes()
    assert info.contact_pixels == 100
    assert info.reflection > 0.35
    assert verify_layers(plate, [layer]) > 120000
    assert plate.getpixel((666, 1333))[0] < plate.getpixel((800, 1333))[0]
    assert plate.getpixel((666, 1370)) != plate.getpixel((800, 1370))
    assert plate.getpixel((800, 950)) == original.getpixel((200, 120))[:3]
    assert plate.getpixel((800, 1550)) == (235, 225, 210)
    plate.putpixel((800, 950), (0, 0, 0))
    with pytest.raises(UnsafeLayout):
        verify_layers(plate, [layer])


def test_key_and_camera_from_empty_scene():
    plate = backdrop()
    d = ImageDraw.Draw(plate)
    d.rectangle((800, 0, 1599, 919), "#47382a")
    d.rectangle((0, 920, 1599, 1599), "#101010")
    frame = NS(stage=NS(horizon=80, angle=12, surface="glass"))
    assert fusion.sample(plate, frame).key == "left"
    assert fusion.sample(ImageOps.mirror(plate), frame).key == "right"
    assert fusion.sample(plate, frame).elevation == 19
    assert fusion.sample(backdrop(), frame).elevation == 11


@pytest.mark.parametrize("angle", [11, 19])
def test_physical_props_are_optional(monkeypatch, angle):
    plan = NS(
        production=Production(edition=7, props=True),
        source=NS(food=True),
        creative=NS(story=NS(prop="none")),
    )
    shot = NS(kind=Kind.SCENE)
    frame = NS(setting="sunlit", anchor="right", stage=None)
    treatment = NS(mood="warm")
    bg = backdrop()
    info, board = fusion.setup(bg, plan, shot, frame, treatment, 0)
    info.elevation = angle
    assert board and "枝叶" in info.props
    box = (720, 70, 1520, 1470)
    subject = Image.new("RGBA", (400, 700), "orange")
    bounds = fusion.support(bg, box, subject, info)
    assert "木质托板" in info.props and info.surface == "wood"
    x, y, r, b = bounds
    assert 0 < x < r < SIZE and 0 < y < b < SIZE and abs((r - x) / (b - y) - 4 / 7) < 0.002
    plan.production.props = False
    info, board = fusion.setup(bg, plan, shot, frame, treatment, 0)
    assert not board and not info.props
    monkeypatch.setattr(fusion, "asset", lambda _: None)
    assert fusion.support(bg, box, subject, info) == box and not info.props


def test_feedback_removes_rejected_prop():
    kind = Kind.DETAIL
    plan = NS(
        production=Production(edition=7, props=True),
        brief=NS(mode="model"),
        checks={kind: NS(fusion=NS(props=["枝叶"]))},
        creative=None,
        scene_checks={},
        shots=[NS(kind=kind, label="细节")],
    )
    rounds = iter([["extra"], []])
    provider = NS(
        can_analyze_art=True,
        review_set=lambda *_: VisualVerdict(scene=[], white=[], feature=[], detail=next(rounds)),
    )
    seen = []
    review_set(
        provider,
        NS(render=lambda _, p, s: seen.append(s.kind in p.production.omit_props)),
        plan,
        None,
        None,
        lambda *_: None,
    )
    assert seen == [True] and plan.review.status == "passed"


def test_ad_head_learns_and_ranks_on_the_same_embedding(monkeypatch):
    x = np.eye(4, dtype=float)
    y = np.arange(1, 5)
    head = fit(x, y)
    assert pairwise(y, x @ head[:-1] + head[-1]) == (6, 1.0)
    calls = []

    def encode(batch):
        calls.append(len(batch))
        return np.eye(1, 512, dtype="f")

    monkeypatch.setattr(aesthetic, "local_encoder", lambda: NS(images=encode))
    judge = aesthetic.AestheticJudge()
    base, ad = judge.predict_pair(None)
    assert calls == [1] and 1 <= ad <= 5 and base is not None
    row = NS(score=81, layout_score=None)
    aesthetic.grade(row, base, ad)
    assert row.score == round(
        0.64 * 81 + 0.12 * np.clip(50 + 25 * (base - 5), 0, 100) + 6 * (ad - 1), 2
    )
    monkeypatch.setattr(aesthetic, "AD_DIGEST", "invalid")
    assert aesthetic.AestheticJudge().predict_pair(None) == (base, None)
    aesthetic.grade(row, None)
    assert row.score == 81 and row.aesthetic is None and row.ad_score is None


def test_no_near_duplicate_between_partitions(tmp_path):
    csv = tmp_path / "ratings.csv"
    csv.write_text("sha256,grade,split\na,1,train\nb,5,test\n")
    with pytest.raises(ValueError, match="近重复"):
        partition({"a": np.array([1.0, 0.0]), "b": np.array([1.0, 0.0])}, csv)
