"""P11 导演、事实边界、整套盲评与成图发布。测试全程不接入付费服务。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_design_tools import sample

from app.application.design.buying import buying_score, reason_pair
from app.application.design.cover import alternate
from app.application.design.director import analyze, colors
from app.application.evaluation.portfolio import ROLES, publish, rank_sets, select_campaign
from app.domain.design.art import Candidate, CreativeDirection, LayoutCheck, Production
from app.domain.design.models import Copy, DesignPlan, Kind
from app.domain.session.memory import Rules


def test_color_evidence_needs_coverage_and_clean_mask():
    im = Image.new("RGBA", (160, 160))
    im.paste("#ff3311", (20, 10, 140, 144))
    assert colors(im) == ("红色", (255, 51, 17), 1)
    im.paste("#ffffff", (20, 70, 140, 144))
    assert colors(im)[0] == ""
    assert not colors(im.convert("RGB"))[0]
    assert not colors(im.resize((25, 25)))[0]


def test_direction_records_constraints_not_unverified_specifications(tmp_path):
    plan, _ = sample(tmp_path)
    plan.brief.auto_style = True
    board = analyze(plan, tmp_path, "高端简约，续航50小时", Rules(palette="cobalt"))
    assert (board.tone, board.palette, board.origin) == ("克制精致", "cobalt", "用户指定")
    assert not board.color and "续航" not in str(board.evidence)
    assert DesignPlan.model_validate_json(plan.model_dump_json()).production.director == board
    assert analyze(plan, tmp_path, "", Rules(face="book")).origin == "品牌记忆"
    assert Production.model_validate({"edition": 13}).director is None


def test_brand_constraints_do_not_expose_free_text_or_override_temporary_style(tmp_path):
    plan, _ = sample(tmp_path)
    plan.brief.auto_style = True
    board = analyze(plan, tmp_path, "不要科技感", Rules(palette="rose"), ("品牌规范",))
    assert board.tone == "柔和细腻" and board.origin == "品牌规范"
    plan.production = Production()
    plan.brief.auto_style = False
    analyze(plan, tmp_path, "改成冷色", Rules())
    assert not plan.production.locked_palette


def test_one_observation_asks_for_visible_components_but_requires_confirmation():
    from app.application.design.ad_planning import _observe, _verified

    questions = []

    def observe(photo, options):
        questions.append(options)
        return {"seen": ["F1", "F2"], "conflict": []}

    source = Image.new("RGB", (80, 100))
    seen, conflict = _observe(SimpleNamespace(observe_ads=observe), source, "白色", category="键盘")
    assert seen == ["白色", "独立数字区"] and not conflict
    assert len(questions) == 1 and "圆形键帽" in questions[0].values()
    report = SimpleNamespace(facts=seen, process=SimpleNamespace(seen=seen))
    row = {"headline": "用白色配桌面", "subtitle": "一整排圆形键帽"}
    assert _verified(row, report, None)[2] == "画面部件未核实"


def test_purchase_advice_requires_product_specific_support():
    assert reason_pair("未知", [], "音箱") is None
    pair = reason_pair("自带线", ["自带线"], "充电宝")
    assert "USB" not in pair.subtitle
    assert "USB-C" in reason_pair("自带线", ["USB-C自带线"], "充电宝").subtitle
    lip = reason_pair("唇妆试色", ["膏体旁有涂抹色块"], "唇妆")
    assert "试色" in lip.subtitle and "持妆" not in str(lip)
    assert buying_score(lip, "唇妆试色") > buying_score(Copy(headline="唇妆试色"), "唇妆试色")


def layout():
    return LayoutCheck(
        bounds=(43, 32, 1400, 1500),
        coverage=0.6,
        long_edge=0.89,
        attempts=1,
        source_match=True,
        contrast=6,
    )


def board():
    return CreativeDirection(tone="克制精致", origin="本品视觉建议", palette="oat", ratio=0.48)


def test_free_composition_uses_geometry_and_respects_locks(tmp_path):
    plan, _ = sample(tmp_path)
    p = plan.production
    p.director = board()
    first = plan.creative.story.scene
    k = Kind.SCENE
    p.candidates[k] = [
        Candidate(
            frame=first, setting=first.setting, anchor="right", variant=0, score=80, metrics={}
        )
    ]
    shot = next(s for s in plan.shots if s.kind == k)
    shot.text = Copy(headline="处处有光", subtitle="给桌角一个新位置")
    plan.checks[k] = layout()
    left = alternate(plan, shot)
    assert left.anchor == "left" and left.treatment.composition.free
    p.director.ratio = 1.9
    assert alternate(plan, shot).treatment.composition.flow == "band"
    p.locked_anchor = "right"
    first.scale = 93
    assert alternate(plan, shot) is None
    p.director.ratio = 0.48
    assert alternate(plan, shot).anchor == "right"
    plan.checks[k].particles = 3
    assert not alternate(plan, shot)
    plan.checks[k].particles = 0
    shot.text = None
    assert not alternate(plan, shot)


def votes():
    return {
        (role, arm): {
            "appeal": 3.7,
            "general": 4,
            "identity": 0.85,
            "intent": 0.03,
            "style": arm * 0.07,
            "reading": 1,
            "grid": np.eye(3)[idx],
            "border": np.array([211, 212, 222]),
            "check": layout(),
            "views": [],
            "title": f"方案{arm}",
        }
        for idx, role in enumerate(ROLES)
        for arm in (0, 1)
    }


def test_joint_vote_cannot_trade_away_real_photos_or_contrast():
    result, rows = board(), votes()
    assert rank_sets(rows, result).name == "BBB" and len(result.options) == 8
    rows["feature", 1]["check"].contrast = 2.4
    rows["scene", 0]["views"] = ["back"]
    assert rank_sets(rows, result).name == "AAB"
    assert {"实拍缺失", "版式核验"} <= set(result.options[-1].reasons)
    rows["detail", 1]["check"].source_match = False
    assert rank_sets(rows, result).name == "AAA"
    rows = votes()
    rows["scene", 1]["grid"] = rows["detail", 0]["grid"]
    rows["feature", 1]["identity"] = 0.57
    rows["detail", 1]["style"] = 0.001
    assert rank_sets(rows, result).name == "AAA"
    assert "构图重复" in result.options[-1].reasons
    rows["feature", 1]["general"] = float("nan")
    with pytest.raises(ValueError):
        rank_sets(rows, result)


def test_no_judge_preserves_first_version(tmp_path):
    plan, _ = sample(tmp_path)
    plan.production.director = board()
    assert "保留" in select_campaign(SimpleNamespace(judge=None), plan, None, tmp_path, None)
    assert not plan.production.director.options


def test_publish_rollback_includes_thumbnails(tmp_path, monkeypatch):
    work = tmp_path / "scratch"
    work.mkdir()
    names = ["scene.jpg", "scene-small.jpg", "feature.jpg", "feature-small.jpg"]
    for name in names:
        (tmp_path / name).write_text("before")
        (work / name).write_text("after")
    replace = Path.replace

    def fail_once(src, dst):
        if src.name == "feature.jpg":
            raise OSError("disk full")
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", fail_once)
    with pytest.raises(OSError):
        publish(tmp_path, work, ["scene", "feature"])
    assert all((tmp_path / name).read_text() == "before" for name in names)
