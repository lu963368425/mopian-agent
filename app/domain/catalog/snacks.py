"""零食的二级品类和品名。入库标题、用户描述与包装 OCR 共享词表。"""

import re
import unicodedata
from typing import NamedTuple

SNACK = "小零食"


class Snack(NamedTuple):
    kind: str = ""
    form: str = ""


# 优先识别成品形态，再看原料或风味。例如巧克力威化、坚果吐司、牛排味素肉。
# 各组依次列出本地 CLIP 文本描述和品名匹配规则。
GROUPS = {
    "辣味素食": (
        "Chinese spicy gluten sticks, dried tofu or spicy konjac strips in snack bags",
        {
            "魔芋": r"魔芋|素毛肚|konjac",
            "豆干": r"豆腐干|豆干|豆皮|豆制品",
            "辣条": r"辣条|亲嘴烧|辣片|面筋|latiao",
            "素肉": r"素肉|素牛排|素鸡|素食零食",
            "笋尖": r"泡椒笋|笋嫩?尖|手剥笋",
        },
    ),
    "海味零食": (
        "crispy roasted seaweed sheets or dried fish snacks",
        {
            "海苔": r"海苔(?!味|风味)|紫菜脆|seaweed",
            "鱼干": r"鱼干|鱼片干|小黄鱼|鱿鱼丝|鱼仔|dried fish",
        },
    ),
    "膨化食品": (
        "a bag of potato chips, corn puffs or popcorn",
        {
            "米饼": r"米饼|仙贝|雪饼|rice crackers?",
            "薯片": r"薯片|[土士]豆片|洋芋片|potato (?:chips?|crisps?)",
            "薯条": r"薯条|薯角|薯丁|potato sticks?",
            "锅巴": r"[锅鍋]巴",
            "爆米花": r"爆米花|玉米花|popcorn",
        },
    ),
    "乳制零食": (
        "small dried milk curds or individual cheese snack sticks",
        {"奶制品": r"奶疙瘩|奶酪棒|奶片|奶豆腐|cheese sticks?"},
    ),
    "饼干糕点": (
        "cookies, biscuits, slices of bread, cake or small pastries",
        {
            "威化": r"威化|wafers?",
            "面包": r"吐司|面包(?!车|服)|多士|全麦三明治|\b(?:toast|bread)\b",
            "饼干": r"饼干|曲奇|薄脆饼|鸡仔饼|千层饼|cookies?|biscuits?|crackers?",
            "月饼": r"月饼|mooncakes?",
            "糕点": r"蛋糕|糕点|米糕|甑糕|甄糕|软糕|桂花糕|桃酥|麻花|沙琪玛|肉松饼|花生酥|花生咸酥|pastries|cakes?",
        },
    ),
    "糖果巧克力": (
        "wrapped candy, chocolate bars, gummies or lollipops",
        {
            "巧克力": r"巧克力(?!味|风味)|脆巧|黑巧|士力架|chocolate|\bchoc\b",
            "口香糖": r"口香糖|chewing gum",
            "棒棒糖": r"棒棒糖|lollipops?",
            "糖果": r"薄荷糖|软糖|硬糖|糖果|奶糖|喜糖|水果糖|糖豆|candy|candies|gummies",
            "果冻": r"果冻|jelly cups?",
        },
    ),
    "肉类零食": (
        "dried pork or beef jerky, braised chicken feet and duck meat snacks",
        {
            "牛肉干": r"牛肉干|牛肉丝|灯影牛肉|牛肉粒|风干牛肉|beef jerky",
            "猪肉脯": r"猪肉脯|猪肉干|猪肉片|猪肉条|pork jerky",
            "鸡爪": r"鸡爪|凤爪|鸡脚|chicken feet",
            "鸭货": r"鸭翅|鸭脖|鸭爪|鸭掌|鸭舌|鸭肉干|黑鸭|鸭货",
            "肉干": r"肉脯|肉干|肉条|肉松|肉肠|鸡肉干|jerky",
        },
    ),
    "果干蜜饯": (
        "dried fruit, dried mango slices, dates, raisins or preserved plums",
        {
            "芒果干": r"芒果干|青芒干|干芒果|dried mango",
            "菠萝蜜干": r"菠?萝蜜干|dried jackfruit",
            "红枣": r"红枣|灰枣|脆枣|大枣|蜜枣|阿胶枣|枣夹|dried dates",
            "梅干": r"话梅|半边梅|酸梅|乌梅|梅干|西梅|梅棒|梅条|prunes?",
            "山楂": r"山楂条|山楂片|山楂干",
            "柿饼": r"蜜柿|柿饼|干柿",
            "陈皮": r"即食甘草陈皮|凉果|九制陈皮|陈皮零食",
            "果干": r"果脯|果干|蜜饯|莓干|杏干|杏条|榴莲干|葡萄干|dried fruit|raisins?",
        },
    ),
    "坚果炒货": (
        "mixed nuts, pistachios, peanuts, walnuts or roasted seeds",
        {
            "开心果": r"开心果|pistachios?",
            "夏威夷果": r"夏威夷果|macadamia",
            "核桃": r"核桃|walnuts?",
            "花生": r"花生米|泡椒花生|花生粘|花生糖|花生仁|花生(?!油)|peanuts?",
            "松子": r"松子|pine nuts?",
            "炒货": r"蚕豆|瓜子|葵花籽|炒货",
            "每日坚果": r"每日坚果|混合坚果|混合果仁|综合果仁|mixed nuts",
            "坚果": r"坚果|果仁|腰果|扁桃仁|巴旦木|鲍鱼果|\b(?:nuts|almonds|cashews)\b",
        },
    ),
}

# 复合礼包先按明确的品名识别，最后才使用这些泛词。
GENERIC = (
    ("膨化食品", r"膨化|虾条|玉米棒|puffed snacks|shrimp (?:flakes|chips|sticks)"),
    ("辣味素食", r"辣卤|辣味素食"),
    ("肉类零食", r"肉类零食|肉类小吃"),
    ("乳制零食", r"乳制零食|奶制零食"),
    ("海味零食", r"海味零食|海鲜零食"),
)
PATTERNS = tuple(
    (Snack(kind, form), re.compile(expr, re.IGNORECASE))
    for kind, (_, forms) in GROUPS.items()
    for form, expr in forms.items()
)


def snack_type(text: str) -> Snack:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    # 去掉完整类名再匹配品名，避免把「糖果巧克力」本身识别成巧克力。
    for kind in GROUPS:
        if kind in text:
            rest = text.replace(kind, "")
            return next((s for s, p in PATTERNS if s.kind == kind and p.search(rest)), Snack(kind))
    # 复合装和类比宣传语中常常同时提到其他食品。
    if re.search(r"每日坚果|混合坚果|综合果仁|混合果仁|每日豆果", text) and re.search(
        r"果干|dried fruit|莓干|葡萄干", text, re.IGNORECASE
    ):
        return Snack("坚果炒货", "每日坚果")
    if re.search(r"脆肉脯|脆肉腩|猪肉脯", text) and "味薯片" not in text:
        return Snack("肉类零食", "猪肉脯" if "猪" in text else "肉干")
    for snack, pattern in PATTERNS:
        if pattern.search(text):
            return snack
    for kind, expr in GENERIC:
        if re.search(expr, text, re.IGNORECASE):
            return Snack(kind)
    return Snack()
