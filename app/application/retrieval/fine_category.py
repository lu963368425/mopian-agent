"""易混品类的用途证据。查询仅接收本轮 Prompt、包装文字与留出后的近邻。"""

import re
from dataclasses import dataclass

import numpy as np

from app.domain.catalog.discovery import QUERIES

BEAUTY = ("彩妆", "护肤品", "香水", "唇妆")
DRINK = ("水瓶", "随行杯")
LABELS = tuple(QUERIES)


@dataclass(frozen=True)
class Kind:
    category: str
    name: str
    words: str
    phrase: str


KINDS = (
    Kind(
        "彩妆",
        "底妆",
        r"粉底|底妆|遮瑕|持妆|气垫霜|\b(?:face makeup|teint longue tenue|liquid makeup)\b|气垫粉|[BC]B霜|\b(?:foundation|skin tint|concealer|bb cream)\b",
        "liquid skin tone foundation makeup in a glass bottle",
    ),
    Kind(
        "彩妆",
        "腮红",
        r"腮红|胭脂|\bblush(?:er)?\b|cheek (?:color|tint)",
        "blush cheek color makeup compact or tube",
    ),
    Kind(
        "彩妆",
        "眼妆",
        r"眼影|睫毛膏|眼线|眉笔|eyeshadow|eye shadow|mascara|eyebrow",
        "eyeshadow makeup palette or mascara",
    ),
    Kind(
        "护肤品",
        "面霜",
        r"面霜|保湿霜|眼霜|精华霜|face cream|cream jar|moisturi[sz]er",
        "moisturizing skincare cream in a round jar",
    ),
    Kind(
        "护肤品",
        "精华",
        r"精华|原液|安瓶|修护液|serum|ampoule|essence",
        "skincare facial serum in a glass dropper bottle",
    ),
    Kind(
        "护肤品",
        "乳液",
        r"乳液|保湿乳|护肤乳|lotion|facial milk|moisture care",
        "bottle of facial moisturizing lotion",
    ),
    Kind("护肤品", "洁面", r"洗面奶|洁面|cleanser|face wash", "tube of facial cleanser"),
    Kind("护肤品", "防晒", r"防晒霜|防晒乳|sunscreen|sunblock", "bottle of facial sunscreen"),
    Kind(
        "香水",
        "香氛",
        r"香水|淡香|香氛|留香|parfum|perfume|eau de toilette",
        "luxury glass perfume spray bottle",
    ),
    Kind(
        "唇妆",
        "唇部彩妆",
        r"唇膏|口红|唇釉|唇彩|唇线|lipstick|lip (?:gloss|balm|line|tint)",
        "tube of lipstick or lip gloss",
    ),
    Kind(
        "水瓶",
        "运动水瓶",
        r"运动(?:水杯|瓶|壶|水壶|水瓶)|健身水壶|骑行水|直饮杯|sports? (?:water )?bottle|shaker bottle",
        "sports water bottle with a flip top cap",
    ),
    Kind(
        "水瓶",
        "保温瓶",
        r"保温瓶|保温壶|真空壶|vacuum flask|insulated (?:water )?bottle",
        "tall narrow water bottle with a screw cap or insulated flask",
    ),
    Kind(
        "水瓶",
        "直饮水瓶",
        r"水瓶|水壶|water bottle|drinking bottle",
        "reusable water bottle with a small tight lid",
    ),
    Kind(
        "随行杯",
        "吸管杯",
        r"吸管杯|吸管随行杯|straw tumbler|cup with straw",
        "travel tumbler with a straw and side handle",
    ),
    Kind(
        "随行杯", "咖啡杯", r"马克杯|咖啡杯|coffee cup|mug", "ceramic coffee mug with a side handle"
    ),
    Kind(
        "随行杯",
        "直身随行杯",
        r"保温杯|随行杯|tumbler|travel cup",
        "travel coffee tumbler with a wide sipping lid",
    ),
)


def keyword(text, within=()):
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    for kind in KINDS:
        if (not within or kind.category in within) and re.search(kind.words, text, re.IGNORECASE):
            return kind
    return None


def conflict(category, title):
    # 防止以化妆品命名的颜色与服装标题混入美妆，同时保留真正的化妆品。
    return category in BEAUTY and bool(
        re.search(
            r"针织衫|毛衣|连衣裙|卫衣|开衫|女士上衣|\bsweater\b|\bcardigan\b", title, re.IGNORECASE
        )
    )


def family_for(base, similarities, labels):
    if not len(similarities):
        return ()
    order = np.argsort(-similarities, kind="stable")[:7]
    if similarities[order[0]] < 0.47:
        return ()
    for family in (BEAUTY, DRINK):
        count = sum(LABELS[labels[i]] in family for i in order)
        if (base in family and count) or (count >= 4 and count >= len(order) * 0.65):
            return family
    return ()


def packaging_family(base, similarities, labels):
    """近邻混杂时可读包装用途词，降低视觉一致性门槛仅用于 OCR 触发。"""
    family = family_for(base, similarities, labels)
    if family or base or not len(similarities) or max(similarities) < 0.47:
        return family
    order = np.argsort(-similarities, kind="stable")[:7]
    return tuple(
        category
        for group in (BEAUTY, DRINK)
        if sum(LABELS[labels[i]] in group for i in order) >= 2
        for category in group
    )


def refine(base, explicit, text, reading, similarities, labels, visual_scores, aspect):
    """优先使用明确用途。证据不足时只给出粗品类，不推断规格。"""
    family = family_for(base, similarities, labels)
    hint = keyword(text)
    if hint and (
        not explicit
        or hint.category == explicit
        or (explicit == "随行杯" and "运动水杯" in text and "随行杯" not in text)
    ):
        return hint.category, hint.name, "用户描述"
    allowed = family or packaging_family(base, similarities, labels)
    pack = keyword(reading, allowed) if allowed else None
    if pack and (not explicit or pack.category == explicit):
        return pack.category, pack.name, "包装用途词"
    if not family or (explicit and explicit not in family):
        return base, "", ""
    if (
        not explicit
        and family == BEAUTY
        and re.search(r"保湿|修护|修复|修屏障|舒缓|补水|hydrating|moistur", reading, re.IGNORECASE)
    ):
        base = "护肤品"
        basis = "包装护肤词"
    else:
        basis = ""
    order = np.argsort(-similarities, kind="stable")[:7]
    preferred = [LABELS[labels[i]] for i in order if LABELS[labels[i]] in family]
    if not preferred:
        return base, "", ""
    kinds = [i for i, k in enumerate(KINDS) if k.category in family]
    best = max(kinds, key=lambda i: visual_scores[i])
    visual = KINDS[best].category
    # 饮具共用圆柱外形。分类犹豫时要求瓶盖/吸管语义和近邻或高宽比同时支持。
    if family == DRINK and not base and not explicit:
        if aspect >= 2.7 and visual == "水瓶":
            base = "水瓶"
        elif preferred.count(visual) >= len(preferred) / 2:
            base = visual
        elif len(preferred) >= 5 and preferred.count(preferred[0]) >= 5:
            base = preferred[0]
        if base:
            basis = "盖型与轮廓"
    if base not in family:
        return base, "", basis
    choices = sorted(
        (i for i in kinds if KINDS[i].category == base), key=lambda i: -visual_scores[i]
    )
    if visual_scores[choices[0]] >= 0.21 and (
        len(choices) == 1 or visual_scores[choices[0]] - visual_scores[choices[1]] >= 0.009
    ):
        return base, KINDS[choices[0]].name, basis or "外观语义"
    return base, "", basis
