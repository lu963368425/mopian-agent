"""Marketing proposals must be traceable, grounded and deterministic in offline mode."""

import pytest
from PIL import Image

from app.application.agents.agent import DesignAgent, ground_direction
from app.application.design.marketing import ROLES, plan_copy, playbook
from app.application.tools.product_tools import CreateInput
from app.application.usecases.conversation import apply_direction, local_direction
from app.domain.catalog.discovery import QUERIES
from app.domain.design.models import Brief, DesignPlan, Kind, Profile
from app.domain.session.chat import Direction


def item(name):
    return Profile(
        category=name,
        name=name,
        color="红色",
        method="test",
        source="本地识别",
        original_size=(120, 160),
    )


@pytest.mark.parametrize("name", [*QUERIES, "牙刷", "未确认"])
def test_local_campaign_groups(name):
    assert len(playbook()[name]) >= 2
    p = item(name)
    selection = plan_copy(Brief(), p, None)
    assert len(selection.ranked) >= 3
    assert selection == plan_copy(Brief(), p, None)
    assert len({g.intent.audience for g in selection.ranked}) >= 3
    assert len({g.intent.pain for g in selection.ranked}) >= 3
    assert len({g.intent.emotion for g in selection.ranked}) >= 3
    assert len({tuple(pair.headline for pair in g.copy.values()) for g in selection.ranked}) >= 3
    for group in selection.ranked:
        assert group.score <= selection.winner.score
        assert set(group.copy) == set(ROLES)
        assert len({v.headline for v in group.copy.values()}) == 3
        assert name not in [s for v in group.copy.values() for s in (v.headline, v.subtitle)]
        assert all(len(v.headline) <= 10 and len(v.subtitle) <= 14 for v in group.copy.values())


def test_user_segment_and_negative_prompt_override_image_tone():
    p = item("游戏耳机")
    bright = Image.new("RGBA", (120, 160), "orange")

    def choose(request):
        return plan_copy(Brief(), p, None, bright, request=request)

    after = choose("想让加班的人下班放松，不要写宿舍组队")
    friends = choose("面向宿舍玩家，强调和朋友开黑的默契，不要工作和加班")
    assert after.summary.basis == friends.summary.basis == "用户需求"
    assert "松弛" in after.summary.emotion and "默契" in friends.summary.emotion
    assert "下班" in after.summary.audience and "组队" in friends.summary.audience
    assert after.winner.copy[Kind.SCENE] != friends.winner.copy[Kind.SCENE]
    assert "惊喜" in choose("挑一份生日礼物").summary.emotion


def test_wish_is_not_a_product_fact():
    for request in (
        "突出用户痛点，怕摔，直接制图",
        "强调想要防摔，做套图",
        "突出情绪价值，给通勤族做一套",
    ):
        assert not local_direction(request, True, None).selling_points
    d = local_direction("卖点是可调节肩带，面向通勤族，直接制图", True, None)
    assert d.selling_points == "可调节肩带"
    group = plan_copy(
        Brief(selling_points=d.selling_points), item("手提包"), None, request="冬天换外套不想换包"
    )
    assert all(g.copy[Kind.FEATURE].subtitle == "可调节肩带" for g in group.ranked)
    assert "厚薄" in group.summary.pain and "外套" in group.summary.audience
    for word in [
        "零负担",
        "再也不漏",
        "全能防摔",
        "销量冠军",
        "闪电快充",
        "原装真皮",
        "超强防震",
        "自带线",
        "红蓝撞色",
    ]:
        fields = Direction(headline=word)
        ground_direction(fields, Direction(), item("手提包"))
        assert not fields.headline


def test_ranked_model_proposals_keep_provenance_and_pair_indexes():
    values = CreateInput(
        ad_scene="售价低至｜全网第一；一起开黑吗｜朋友上线等你组队；随心看一看｜生活更美好",
        ad_feature="全能防摔｜放心用；默契上线啦｜和朋友一起开局；不带数据｜今晚快乐",
        ad_detail="；桌边亮点｜看头顶这段弧线；",
    )
    selection = plan_copy(
        Brief(),
        item("游戏耳机"),
        None,
        proposals={k: getattr(values, "ad_" + k) for k in ROLES},
        request="朋友一起组队开黑",
    )
    assert selection.winner.source == "主模型"
    assert [v.headline for v in selection.winner.copy.values()] == [
        "一起开黑吗",
        "默契上线啦",
        "桌边亮点",
    ]
    for phrase in ("全网第一", "生活更美好", "放心用"):
        assert phrase not in str(selection.ranked)
    assert CreateInput(ad_scene="a" * 99).ad_scene == ""


def test_locked_ocr_cue_survives_multigroup_and_manual_edits():
    p = item("水瓶")
    p._copy_cues = ("按键",)
    request = "做一套，别加容量。测试标记不转存"
    plan = DesignAgent(None, False).compose(
        Brief(),
        p,
        None,
        proposals={"feature": "顶级保温｜超大容量；水跟着你走｜陪你出发"},
        request=request,
    )
    assert plan.marketing.evidence == {Kind.FEATURE: "包装文字"}
    assert "一键开盖" in plan.shots[2].text.subtitle
    assert "容量" not in str(plan.shots)
    data = plan.model_dump_json()
    assert all(v not in data for v in ["顶级保温", "水跟着你走", "测试标记不转存"])
    assert DesignPlan.model_validate_json(data).marketing == plan.marketing
    assert (
        DesignPlan.model_validate_json(plan.model_dump_json(exclude={"marketing"})).marketing
        is None
    )
    apply_direction(plan, Direction(headline="我指定的标题"))
    apply_direction(plan, Direction(target=Kind.DETAIL, hide_text=True))
    assert (
        plan.shots[0].text.headline == "我指定的标题"
        and not plan.shots[3].text
        and not plan.shots[1].text
    )


def test_unknown_power_product_never_borrows_electricity_claims():
    p = item("充电宝")
    p.source = "通用文案"
    result = plan_copy(
        Brief(), p, None, proposals={"scene": "出门有电｜给手机补电；赶车也能充｜备用电源随身带"}
    )
    assert result.summary.basis == "用途待核对"
    assert all("电" not in str(g.copy) for g in result.ranked)


def test_copy_edits_are_isolated_from_cached_campaigns():
    def draft():
        return plan_copy(Brief(), item("手提包"), None, request="下班去约会")

    shot = draft().winner.copy[Kind.SCENE]
    original = shot.headline
    shot.headline = "一次性指定文案"
    assert draft().winner.copy[Kind.SCENE].headline == original


def test_motivation_changes_with_condition_not_user_identity():
    p = item("随行杯")
    reminder = plan_copy(Brief(), p, None, request="工作一忙就忘记喝水，想看到就记起来")
    school = plan_copy(Brief(), p, None, request="给学生做，校园场景")
    assert "忘" in reminder.summary.pain or "想不起" in reminder.summary.pain
    assert "学生" in school.summary.audience
    assert "一键" not in str(reminder.ranked)
    assert reminder.winner.copy[Kind.SCENE] != school.winner.copy[Kind.SCENE]


@pytest.mark.parametrize(
    "persona",
    ["喜欢对镜自拍的人", "喜欢在宿舍和朋友组队的玩家", "上班族", "喜欢听音箱的用户", "学生党"],
)
def test_audience_is_not_a_product_search_term(persona):
    from app.application.retrieval.search_terms import local_terms

    prompt = f"给{persona}做一套商品图"
    assert local_terms("", prompt) is None
    assert local_direction(prompt, True, None).name == ""
    assert local_terms("", f"给这款旅行餐具做套图，面向{persona}").category == "旅行餐具"
    assert local_terms("手机壳", prompt).category == "手机壳"
    assert local_terms("", "给这款扫地机器人做套图").category == "扫地机器人"
