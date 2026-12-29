"""卖点先验事实核对与单次局部改写。未知信息绝不通过改写变成卖点。"""

import re
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from app.application.evaluation.copy_review import compact
from app.application.evaluation.selling_review import judge, supports, tokens
from app.domain.design.models import Copy


@dataclass(frozen=True)
class Decision:
    anchor: str
    setting: tuple[str, ...]
    action: tuple[str, ...]
    alternate: Copy

    def fit(self, pair):
        text = pair.headline + pair.subtitle
        return (any(x in text for x in self.setting), any(x in text for x in self.action))


@cache
def decisions():
    path = Path(__file__).resolve().parents[3] / "knowledge/selling.toml"
    items = tomllib.loads(path.read_text("utf8"))["decisions"]
    return {
        fact: Decision(a, tuple(s.split()), tuple(b.split()), Copy(headline=h, subtitle=n))
        for fact, (a, s, b, h, n) in items.items()
    }


def reason_score(pair, decision):
    """同一量表用于所有作者。场景与具体动作必须同时出现才给完整分。"""
    if not decision:
        return 0
    setting, action = decision.fit(pair)
    score = int(setting) + 2 * int(action) + 3 * int(setting and action)
    if len(tokens(pair.headline) & tokens(pair.subtitle)) >= 3:
        score -= 2
    return score


def local_revision(original, fact, facts, decision):
    if not decision:
        return None
    alt = decision.alternate
    if fact == "自带线" and "USB-C自带线" in facts:
        alt = alt.model_copy(update={"subtitle": "自带 USB-C 充电线，不用再单独找线"})
    setting, action = decision.fit(original)
    # 已有场景的稿件，尽量只改解释句。改完仍须过锁定事实、竞品去重与评审。
    if (
        setting
        and not action
        and supports(alt.subtitle, fact)
        and not original.headline.endswith("？")
    ):
        revised = alt.model_copy(update={"headline": original.headline})
        if all(decision.fit(revised)) and not (tokens(revised.headline) & tokens(revised.subtitle)):
            return revised, "保留原题，在副句补上选购动作"
    if not setting or not action:
        return alt, "补足使用场景与选择理由"
    return None


# 只有表达和长度问题可修复。未经证实的功能、矛盾、价格和口碑禁止沿用任何半句。
CONFLICT = re.compile(
    r"并非|不是|没有|不含|不带|不支持|非圆|另购|需另|不自带|无充电线|无需充电线|不提供|无此|不具备|不含有|并不|不具|并没|"
    r"不需要充电线|无需线|不用线|无须线|无耳塞|耳塞套|入耳无感|无感|音质|防噪|"
    r"掉妆|锁妆|润唇|唇纹|显色|褪色|不卡|贴合|稳固|不松|不易掉|不磨|不伤|"
    r"回购|热卖|爆单|畅销|首选|好评|亲测|用户|买家|客服|加微|私聊|链接|满减|折扣|"
    r"续航|延时|瓦数|毫安|毫升|小时|分钟|秒充|保修|持妆|不沾|更快|更轻|强效|"
    r"全兼容|兼容|适配|磁吸|电量显示|随赠|随附|附送|送耳|赠|真金|镀金|皮革|金属|塑料|硅胶|陶瓷"
)
REPAIRABLE = {"遗漏关键卖点", "缺少第二层信息", "标题复述", "篇幅不合适", "空泛套话"}


def review_feature(raw, fact, facts, profile, purpose, screen):
    """保留至少一行能追溯到作者的完整文字，返回合格稿、修改说明或拦截原因。"""
    parts = re.split(r"[｜|]", raw)
    if len(parts) != 2 or not all(v.strip() for v in parts):
        return None, "", "主副句格式"
    h, s = (v.strip() for v in parts)
    if len(h) > 16 or len(s) > 36 or len(compact(h)) < 3:
        return None, "", "主副句长度"
    if CONFLICT.search(compact(raw)) or any(
        supports(part, other) and other not in facts for part in (h, s) for other in decisions()
    ):
        return None, "", "冲突或额外承诺"
    draft = Copy(headline=h, subtitle=s)
    # 先查附加主张。即便漏写了主卖点也不允许跳过此步。
    reason = judge(draft, fact=fact, facts=facts, purpose=purpose).reason
    if reason and reason not in REPAIRABLE:
        return None, "", reason
    verified = screen(draft, fact, profile, relaxed=True)
    if not verified:
        return None, "", "未核实用词或品名"
    reason = judge(verified, fact=fact, facts=facts, purpose=purpose).reason
    if not reason and len(verified.headline) <= 10 and len(verified.subtitle) <= 17:
        return verified, "" if verified == draft else "按本品事实规范术语", ""
    decision = decisions().get(fact)
    if (reason and reason not in REPAIRABLE) or not decision:
        return None, "", reason or "篇幅不合适"
    # 避免把无关泛句嫁接到本品上，保留的半句必须独立关联商品或选购场景。
    alt = decision.alternate
    for keep_head, pair, note in (
        (
            True,
            Copy(headline=verified.headline, subtitle=alt.subtitle),
            "保留模型标题，补足已核实的卖点",
        ),
        (
            False,
            Copy(headline=alt.headline, subtitle=verified.subtitle),
            "保留模型副句，改用具体选购场景",
        ),
    ):
        kept = pair.headline if keep_head else pair.subtitle
        if (
            pair == alt
            or len(compact(kept)) < 4
            or not (
                supports(kept, fact)
                or any(word in kept for word in decision.setting + decision.action)
            )
        ):
            continue
        fixed = screen(pair, fact, profile)
        if (
            fixed
            and not CONFLICT.search(compact(fixed.headline + fixed.subtitle))
            and not judge(fixed, fact=fact, facts=facts, purpose=purpose).reason
        ):
            return fixed, note, ""
    return None, "", reason or "无法保留合格半句"
