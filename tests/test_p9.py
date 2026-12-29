"""P9 的跨模态一致性、退避上限、实拍保护，均使用本地样本。"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from app.application.design.ad_planning import discover_fact, plan_angles
from app.application.evaluation.relevance import mismatch, red_accent, review_print
from app.application.harness.budget import Budget
from app.domain.design.models import Copy, Kind, ModelHTTPError, SellingReport, StudioError
from app.domain.execution import Limits
from app.infrastructure.llm import flash_gate
from app.infrastructure.rendering import resolution
from app.infrastructure.vector.semantic_index import category_support


def test_three_independent_votes_ignore_holdout_and_duplicates():
    scores = np.array([0.998, 0.9, 0.82, 0.78, 0.67, 0.6])
    images = [
        NS(product_id=str(k), category=c)
        for k, c in enumerate(["唇妆", "唇妆", "唇妆", "唇妆", "唇妆", "彩妆"])
    ]
    gallery = NS(assets=images, multi={"sig": scores[:, None], "dino": scores[:, None]})
    mask = np.array([1, 0, 1, 1, 1, 1], bool)
    query = {"sig": np.ones(1), "dino": np.ones(1)}
    assert category_support("唇妆", gallery, mask, scores, query) == ("CLIP", "SigLIP 2", "DINOv2")
    images[2].product_id = images[3].product_id = images[4].product_id
    assert not category_support("唇妆", gallery, mask, scores, query)
    assert not category_support("唇妆", gallery, mask, scores, None)


def test_flash_bounded_cooldown(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(
        flash_gate,
        "time",
        NS(
            monotonic=lambda: now[0],
            time=lambda: now[0],
            sleep=lambda t: now.__setitem__(0, now[0] + t),
        ),
    )
    budget = Budget(Limits())
    for wait in [0, 2, 6, 12]:
        with pytest.raises(ModelHTTPError), flash_gate.flash_slot(tmp_path, budget) as ms:
            assert ms == wait * 1000
            raise ModelHTTPError("busy", 429, "1305")
    with pytest.raises(StudioError, match="冷却期"), flash_gate.flash_slot(tmp_path, budget):
        pytest.fail()
    assert budget.requests == 0 and now[0] == 20


@pytest.mark.parametrize(
    "bad", ["衣服不用换", "细看压盘纹路", "持妆不沾杯", "真人上唇实拍", "多支并排", "试色看斜切面"]
)
def test_relevance_is_applied_to_complete_text(bad):
    assert mismatch("唇妆", Kind.FEATURE, Copy(headline="唇色试色", subtitle=bad), ["唇妆试色"])


def test_preserve_explicit_text_skip_hidden_and_recheck_detail():
    m = NS(
        editorial=NS(protected={Kind.SCENE}, anchors={}),
        rejections={},
        selling=NS(facts=["膏体斜切面"]),
        evidence={},
    )
    fixed = Copy(headline="衣服不用换")
    plan = NS(
        marketing=m,
        profile=NS(category="唇妆", name="口红"),
        shots=[
            NS(kind=Kind.SCENE, text=fixed),
            NS(kind=Kind.FEATURE, text=None),
            NS(kind=Kind.DETAIL, text=Copy(headline="细看压盘纹路", subtitle="错误")),
        ],
    )
    review_print(plan)
    assert plan.shots[0].text == fixed and plan.shots[1].text is None
    assert "膏体" in plan.shots[2].text.subtitle


def test_missing_primary_one_real_evidence_stage_and_no_second_observation():
    sent = []

    class Fake:
        def observe_ads(self, photo, options):
            sent.append(1)
            return {
                "seen": [k for k, v in options.items() if v in ("唇妆试色", "膏体斜切面")],
                "conflict": [],
            }

        def write_angles(self, brief):
            sent.append(2)
            assert "膏体斜切面" in brief["本品依据"] and "礼盒外观" not in brief["本品依据"]
            return []

    report = SellingReport(audience="", concern="", motive="")
    subject = Image.new("RGBA", (100, 100), "red")
    observation = discover_fact(report, Fake(), subject, "唇妆")
    plan_angles(report, Fake(), subject, NS(), "唇妆", [], [], observation)
    assert (
        sent == [1, 2] and report.primary == "唇妆试色" and report.process.observation == "已确认"
    )
    assert red_accent(subject)
    subject.putalpha(0)
    assert not red_accent(subject)


def test_sr_preserves_original_including_alpha_and_tiling():
    class Double:
        def run(self, _, feed):
            return [np.repeat(np.repeat(feed["input"], 3, axis=2), 3, axis=3) + 0.01]

    src = Image.new("RGBA", (207, 218), (185, 76, 98, 255))
    src.paste((25, 0, 0, 0), (0, 0, 10, 218))
    old = src.tobytes()
    out = resolution.reconstruct(src, Double())
    assert old == src.tobytes() and out.size == (621, 654)
    assert (
        out.getchannel("A").tobytes()
        == src.resize(out.size, Image.Resampling.LANCZOS).getchannel("A").tobytes()
    )
    assert out.getpixel((600, 601)) == out.getpixel((509, 500))


def test_sr_skip_food_and_missing_weights(tmp_path, monkeypatch):
    src = Image.new("RGBA", (130, 120), "white")
    monkeypatch.setattr(resolution, "WEIGHTS", tmp_path / "missing")
    profile = NS(warnings=[], enhancement="", category="小零食", name="花生")
    plan = NS(source=NS(food=True), profile=profile, references=None, brief=NS(name=""), shots=[])
    assert resolution.enhance_display(plan, src) is src and not profile.warnings
    plan.source.food = False
    profile.category = profile.name = "唇妆"
    assert resolution.enhance_display(plan, src) is src and profile.enhancement == "常规缩放"
