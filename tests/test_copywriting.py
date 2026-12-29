"""自动广告文案与品名、用户指定文字、已验证的事实相互独立。"""

import pytest
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent, ground_direction
from app.application.design.copywriting import draft_copy, feature_copy, label_cues
from app.application.usecases.conversation import apply_direction
from app.domain.catalog.discovery import QUERIES
from app.domain.design.art import ForegroundCheck
from app.domain.design.models import Brief, Concept, Copy, Kind, Profile
from app.domain.session.chat import Direction


def product(name):
    return Profile(
        name=name,
        category=name,
        color="蓝色",
        method="test",
        source="test",
        original_size=(180, 320),
    )


@pytest.mark.parametrize("key", [*QUERIES, "电动牙刷", "桌面制冰机"])
def test_default_advertising_roles(key):
    plan = DesignAgent(None, False).compose(Brief(name=key), product(key), None)
    lines = [s.text.headline for s in plan.shots if s.text]
    assert len(set(lines)) == 3
    assert plan.shots[1].text is None
    assert key not in str(plan.shots)
    assert "印象" not in str(plan.shots)
    assert plan.profile.category == key


def test_proof_is_from_subject_and_differs_across_skus():
    p = product("手机壳")
    im = Image.new("RGBA", (180, 320), "#222222")
    plain = draft_copy(Brief(), p, None, im)
    draw = ImageDraw.Draw(im)
    draw.rectangle((20, 20, 32, 40), fill="#dbad67")
    assert "金纹" not in str(draft_copy(Brief(), p, None, im))
    assert draft_copy(Brief(), p, None, im) == draft_copy(Brief(), p, None, im.copy())
    draw.line((0, 312, 175, 0), fill="#d9a957", width=3)
    assert "金纹" in draft_copy(Brief(), p, None, im)[Kind.FEATURE].headline
    assert "金纹" not in str(plain)
    assert "金纹" not in str(draft_copy(Brief(selling_points="可折叠"), p, None, im))
    p.foreground = ForegroundCheck(before=0.6, after=0.98, restored=True)
    assert "金纹" not in str(draft_copy(Brief(), p, None, im))


def test_background_is_not_evidence():
    im = Image.new("RGBA", (180, 320), "#222222")
    draw = ImageDraw.Draw(im)
    draw.rectangle((30, 170, 80, 220), fill=(12, 82, 131, 0))
    args = (Brief(), product("游戏耳机"), None, im)
    assert "蓝" not in str(draft_copy(*args))
    draw.rectangle((30, 170, 80, 220), fill=(12, 82, 131, 255))
    assert "蓝" in draft_copy(*args)[Kind.DETAIL].headline


def test_user_proof_and_compact_feature():
    p = product("手提包")
    assert feature_copy(Brief(selling_points="可调节肩带"), p) == Copy(
        headline="长短自己定", subtitle="可调节肩带"
    )
    assert feature_copy(Brief(selling_points="可调节肩带、内置分隔、内置分隔"), p) == Copy(
        headline="可调节肩带", subtitle="内置分隔"
    )
    assert feature_copy(Brief(selling_points="带拉链"), p) == Copy(headline="带拉链")
    assert feature_copy(Brief(selling_points="无" * 38 + "、独立包装"), p).subtitle == "独立包装"
    assert len(p.warnings) == 1


def test_block_labels_unsupported_claims_and_repeats():
    p = product("手机壳")
    bad = Concept(
        category=p.name, headline="手机壳", detail="细节近赏", feature=Copy(headline="军规防摔")
    )
    proposals = {
        "scene": "周五换新装｜搭配周末的好心情",
        "feature": "周五换新装！｜继续出发",
        "detail": "透明也防摔｜军工材质",
    }
    copy = draft_copy(Brief(), p, bad, proposals=proposals)
    assert copy[Kind.SCENE].headline == "周五换新装"
    assert copy[Kind.FEATURE].headline != "周五换新装！"
    assert "防摔" not in str(copy) and "手机壳" not in str(copy)
    for name in ("手机壳", "黑色 · 印象", "全包防摔"):
        d = Direction(headline=name, subtitle=name)
        ground_direction(d, Direction(), p)
        assert not d.headline and not d.subtitle
    plan = DesignAgent(None, False).compose(Brief(), p, None)
    apply_direction(plan, Direction(headline="手机壳", subtitle="我指定的标题"))
    assert plan.shots[0].text == Copy(headline="手机壳", subtitle="我指定的标题")


def test_same_model_call_can_write_three_different_angles():
    p = product("手提包")
    idea = Concept(
        category=p.category,
        headline="今天去看展",
        scene_note="拎上就出发",
        feature=Copy(headline="腾出一只手", subtitle="挎在肩上去买花"),
        detail="提带看这里",
        detail_note="手提包",
    )
    copy = draft_copy(Brief(), p, idea)
    assert copy[Kind.SCENE].subtitle == "拎上就出发"
    assert copy[Kind.FEATURE] == idea.feature
    assert copy[Kind.DETAIL] == Copy(headline="提带看这里")
    assert draft_copy(Brief(selling_points="带提手"), p, idea)[Kind.FEATURE] == Copy(
        headline="带提手"
    )


def test_known_product_cues_and_unverified_retrieval():
    profile = product("充电宝")
    profile.source = "通用文案"
    profile._copy_cues = label_cues("限时优惠 纯钛 促销 199")
    safe = draft_copy(Brief(), profile, None, proposals={"scene": "出门不愁电｜给手机补电"})
    assert "电" not in str(safe) and "插座" not in str(safe)
    assert "199" not in str(safe)
    profile._copy_cues = label_cues("自带USB C充电线 10000mAh 199元")
    feature = draft_copy(Brief(), profile, None)[Kind.FEATURE]
    assert feature.headline == "少带一根线" and "199" not in str(feature)
    assert not label_cues("不自带充电线")
    assert not label_cues("不支持一键开盖")
    profile = product("水瓶")
    profile._copy_cues = label_cues("一键开盖设计 316L内胆 真空保温")
    copy = draft_copy(Brief(), profile, None)
    assert "一键开盖" in copy[Kind.FEATURE].subtitle and "保温" not in str(copy)
    assert "316" not in profile.model_dump_json() and "按键" not in profile.model_dump_json()


def test_high_priority_user_title_and_command_not_part_of_proof():
    from app.application.usecases.conversation import local_direction

    d = local_direction("商品名是手提包，卖点是可调节肩带，直接制图", True, None)
    assert d.selling_points == "可调节肩带"
    p = product("手提包")
    hint = Direction(headline=p.name, subtitle="由我指定")
    ground_direction(d := hint.model_copy(), hint, p)
    assert d == hint


def test_optional_model_suggestions_do_not_break_valid_commands():
    from app.application.tools.product_tools import CreateInput

    parsed = CreateInput.model_validate(
        {
            "ad_detail": None,
            "ad_scene": "只留这一刻｜下班一起走",
            "ad_feature": {"title": "猜测的价格"},
            "name": "手提包",
        }
    )
    assert parsed.name == "手提包" and parsed.ad_scene == "只留这一刻｜下班一起走"
    assert parsed.ad_detail == parsed.ad_feature == ""


def test_choosing_previous_supporting_copy_as_title_does_not_double_it():
    plan = DesignAgent(None, False).compose(Brief(), product("手提包"), None)
    note = plan.shots[0].text.subtitle
    apply_direction(plan, Direction(headline=note))
    assert plan.shots[0].text == Copy(headline=note)
