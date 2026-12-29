"""新旧计划、同类差异、三种语气、卖点锁与审稿证据。"""

from types import SimpleNamespace

import pytest

from app.application.agents.planning import design_graph
from app.application.design.selling import VOICES, drafts, model_brief, playbook, prioritize
from app.application.evaluation.selling_review import judge
from app.application.evaluation.set_review import invalidate_review
from app.application.tools.selling_copy import selling_copy
from app.domain.design.art import Production
from app.domain.design.models import (
    Brief,
    Copy,
    DesignPlan,
    EditorialReview,
    Kind,
    MarketingSummary,
    Profile,
    Shot,
)
from app.domain.session.chat import Direction


def plan():
    return DesignPlan(
        profile=Profile(
            category="音箱",
            name="桌面音箱",
            color="黑色",
            source="本地识别",
            method="local",
            original_size=(400, 200),
        ),
        marketing=MarketingSummary(
            editorial=EditorialReview(combinations=1, protected=[Kind.FEATURE]),
            label_fact="USB一线通",
            evidence={Kind.FEATURE: "包装文字"},
            groups=2,
            audience="桌面音响用户",
            pain="布线",
            emotion="简洁",
            basis="本品信息",
        ),
        brief=Brief(),
        background="local",
        production=Production(edition=13, selling_version=1),
        shots=[
            Shot(
                kind=k,
                label=k,
                text=None
                if k == Kind.WHITE
                else Copy(headline="USB 一线连接", subtitle="沿桌面走线")
                if k == Kind.FEATURE
                else Copy(headline="原来的一行字"),
            )
            for k in Kind
        ],
    )


def test_sale_tool_is_part_of_actual_dag_and_can_resume():
    p = plan()
    t = SimpleNamespace(
        plan=p,
        prod=p.production,
        extras={},
        pending={},
        renderer=None,
        done={("verify_source", ""), ("plan_campaign", ""), ("edit_campaign", "")},
    )
    assert design_graph(t).ready(t.done) == [("selling_copy", "")]
    first = selling_copy(p)
    t.done.add(("selling_copy", ""))
    restored = DesignPlan.model_validate_json(p.model_dump_json())
    assert selling_copy(restored) == first
    assert restored.marketing.selling == p.marketing.selling
    assert design_graph(t).ready(t.done) == [("direct_shots", "")]
    t.done.remove(("selling_copy", ""))
    t.prod.selling_version = 0
    assert design_graph(t).ready(t.done) == [("direct_shots", "")]
    invalidate_review(restored)
    assert restored.marketing.selling is None


@pytest.mark.parametrize("voice", VOICES)
def test_three_voices_are_deliverable(voice):
    p = plan()
    before = p.model_copy(deep=True)
    selling_copy(p, "用" + voice + "写卖点")
    r = p.marketing.selling
    assert r.choice == voice
    assert "布线" in r.motive and "走线" in r.concern
    assert len(r.references) == 2 and all(h.page.startswith("https://") for h in r.references)
    assert len({v.text.headline for v in r.voices if v.voice in VOICES}) == 3
    assert p.shots[2].text == next(v.text for v in r.voices if v.voice == voice)
    assert "USB" in str(p.shots[2].text)
    assert all(p.shots[k] == before.shots[k] for k in (0, 1, 3))


def test_all_supported_angles_supply_three_reviewable_pairs():
    for fact in playbook():
        rows = list(drafts(fact, [fact], Copy(headline="样例"), []))
        assert {voice for voice, _ in rows} == set(VOICES)
        for voice, copy in rows:
            v = judge(copy, fact=fact, facts=[fact], purpose="")
            assert not v.reason, (voice, fact, v.reason)
            assert len(v.scores) == 6


@pytest.mark.parametrize("condition", ["卖点", "原话", "排除", "隐藏", "已指定", "偏好"])
def test_protected_text(condition):
    p = plan()
    if condition == "卖点":
        p.brief.selling_points = "支持多种输入方式"
    if condition == "隐藏":
        p.shots[2].text = None
    before = p.shots[2].model_copy(deep=True)
    selling_copy(
        p,
        "不要提桌面" if condition == "排除" else "",
        Direction(target=Kind.FEATURE, headline="按客户要求") if condition == "已指定" else None,
        ("", "", "包装用语") if condition == "原话" else None,
        "none" if condition == "偏好" else None,
    )
    assert before == p.shots[2] and not p.marketing.selling.voices


def test_cases_are_not_product_facts_or_copy():
    p = plan()
    p.marketing.label_fact = ""
    p.marketing.evidence = {}
    p.marketing.editorial.protected = []
    p.shots[2].text = None
    selling_copy(p)
    assert p.marketing.selling.references
    assert not p.marketing.selling.primary and not p.shots[2].text
    args = {"fact": "USB一线通", "facts": ["USB一线通"], "purpose": "收线"}
    for label in ("支持蓝牙", "零延迟", "价格第一", "JLab", "原稿示例"):
        assert judge(
            Copy(headline="USB 一线连接", subtitle="电脑接线" + label),
            references=["JLab", "原稿示例"],
            **args,
        ).reason
    assert judge(Copy(headline="客厅音乐会", subtitle="你和我的歌单"), **args).reason
    assert judge(
        Copy(headline="USB 一线连接", subtitle="屏幕下方走线"), required=["直边"], **args
    ).reason


def test_product_differences_rank_before_common_appearance_and_are_not_absolute():
    assert prioritize(["外侧带子", "深色包面"], set(), "", ["深色包面"])[0] == "深色包面"
    cues = ["猫耳轮廓", "深色配蓝"]
    assert prioritize(cues, set(), "", ["猫耳轮廓"])[0] == "深色配蓝"
    assert prioritize(cues, set(), "猫耳轮廓", ["猫耳轮廓"])[0] == "猫耳轮廓"
    assert prioritize(cues, {"猫耳轮廓"}, "深色配蓝", [])[0] == "猫耳轮廓"
    assert not model_brief(["蓝牙通话"], "音箱", "")
    data = model_brief(["蓝牙通话"], "手表", "日常对话，不传私人电话")
    assert "私人电话" not in str(data)
    assert data["偏好语气"] == "日常对话"


@pytest.mark.parametrize(
    "change",
    ["better", "weaker", "unclear", "unsafe", "missing", "manual", "low_copy", "same", "lost"],
)
def test_real_layout_tie_break_changes_only_approved_shot(tmp_path, change):
    from copy import deepcopy

    from app.application.evaluation.selling_review import trial_layout

    k = Kind.FEATURE
    p = plan()
    selling_copy(p)
    r = p.marketing.selling
    a, b = r.voices[:2]
    b.scores = {"合计": sum(a.scores.values()) - (3 if change == "low_copy" else 1)}
    if change == "same":
        b.text = a.text
    r.voice_locked = change == "manual"
    first = SimpleNamespace(
        score=85,
        ad_score=3.6,
        metrics={"reading": 0.8, "quiet": 0.7, "distribution": 0.7, "caption_px": 48},
    )
    check = SimpleNamespace(
        source_match=True, contrast=7, crop=False, long_edge=0.84, take_ids=[1], particles=0
    )
    original = SimpleNamespace(
        marketing=p.marketing,
        shots=p.shots,
        checks={k: check},
        production=SimpleNamespace(candidates={k: [first]}, unified=False),
        creative=SimpleNamespace(options={k: [first]}),
    )
    original.model_copy = lambda deep: deepcopy(original)
    called = []

    def render(folder, trial, shot, destination):
        called.append(shot.text)
        assert trial is not original and shot.text == b.text
        assert k not in trial.production.candidates and k not in trial.creative.options
        row = deepcopy(first)
        row.ad_score = 3.62 if change == "weaker" else 3.9
        if change == "unclear":
            row.metrics["caption_px"] = 28
        if change == "unsafe":
            trial.checks[k].source_match = False
        if change == "lost":
            trial.checks[k].take_ids = []
        trial.production.candidates[k] = trial.creative.options[k] = [row]
        (destination / "feature.jpg").write_bytes(b"new")
        if change != "missing":
            (destination / "feature-small.jpg").write_bytes(b"new")

    for name in ("feature.jpg", "feature-small.jpg"):
        (tmp_path / name).write_bytes(b"old")
    for _ in range(2):
        trial_layout(SimpleNamespace(render=render), tmp_path, original, p.shots[2])
    winner = b if change == "better" else a
    assert r.choice == winner.voice and p.shots[2].text == winner.text
    assert len(called) == int(change not in ("manual", "low_copy", "same"))
    for name in ("feature.jpg", "feature-small.jpg"):
        assert (tmp_path / name).read_bytes() == (b"new" if change == "better" else b"old")
