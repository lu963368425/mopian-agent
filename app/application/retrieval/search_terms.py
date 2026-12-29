"""生成品类和平台短词，不允许让模型生成请求地址、平台或入库策略。"""

import re

from app.domain.catalog.discovery import QUERIES, SearchTerms
from app.domain.design.models import StudioError
from app.domain.retrieval.references import category_for

# 离线亦可识别明确的品名。词典只用于补译或规范化，不作为品类白名单。
LOCAL_NAMES = {
    "电动牙刷": "electric toothbrush",
    "空气炸锅": "air fryer",
    "咖啡机": "coffee maker",
    "台灯": "desk lamp",
    "筋膜枪": "massage gun",
    "吹风机": "hair dryer",
    "扫地机器人": "robot vacuum",
    "榨汁机": "juicer",
    "打印机": "printer",
}
FEATURES = {
    "便携": "portable",
    "无线": "wireless",
    "折叠": "foldable",
    "儿童": "kids",
    "声波": "sonic",
    "手持": "handheld",
    "迷你": "mini",
    "机械": "mechanical",
}


# “给喜欢自拍的人做图”中的宾语是受众，不能作为新品类发往商品搜索服务。
_AUDIENCE = re.compile(
    r"(?:送给|面向|针对|给|为|目标人群[是为：:]?|受众[是为：:]?)\s*"
    r"[^，。！？、；;,：:\n]{0,32}?"
    r"(?:的人(?:群)?|的用户|顾客|玩家|朋友|消费者|学生党?|上班族|通勤族|宝妈|家长|白领|人群|年轻人|爱好者|打工人|同事|同学|客户|用户)"
    r"(?=\s*(?:制作|生成|设计|做|出图|拍|写|找参考|搜索|[，,。！；;\n]|$))"
)


def product_request(text: str) -> str:
    """只用于提取商品线索，营销策划和对话仍使用原始需求。"""
    return _AUDIENCE.sub("", text)


def named_product(text, name=""):
    if not name:
        match = re.search(
            r"(?:给|为|这是|这款|这台|这个|商品名是|商品名称是)(?:这|那|一)?[只个款套副双件台支把]?"
            r"([\u3400-\u9fff]{2,14}?)(?:制作|生成|设计|做|出图|找参考|搜索|[，,。]|$)",
            text,
        )
        if match and not re.search(
            r"看|图|先|参考|平台|对标|分析|风格|帮|设计|做|制作|宣传|不要|只|检索|采集|给|为|要求",
            match[1],
        ):
            name = match[1]
    name = re.sub(r"^(?:这|一)[只个款套副双件台支把]", "", name.strip())
    name = re.sub(r"^(?:白色|黑色|蓝色|红色|绿色|粉色|灰色|黄色|紫色|橙色)(?:的)?", "", name)
    if name in {"商品", "产品", "物品", "它", "我的", "同类商品"}:
        return ""
    try:
        return SearchTerms(category=name).category
    except ValueError:
        return ""


def local_terms(name, text):
    text = product_request(text)
    candidate = named_product(text, name)
    evidence = candidate or text
    category = category_for(name) or category_for(candidate)
    if not category:
        category = next(
            (k for k, en in LOCAL_NAMES.items() if k in evidence or en in evidence.lower()), ""
        )
    if not category and candidate:
        # 特征影响搜索词，不能把便携版和普通版拆进两个库。
        feature = next((k for k in FEATURES if candidate.startswith(k)), "")
        base = candidate.removeprefix(feature).removeprefix("的")
        category = base if len(base) >= 2 else candidate
    category = category or category_for(text)
    if not category:
        return None
    modifier = next((k for k in FEATURES if k in (candidate or text) and k not in category), "")
    english = QUERIES.get(category, LOCAL_NAMES.get(category, ""))
    try:
        return SearchTerms(
            category=category,
            english=english,
            modifier=modifier,
            english_modifier=FEATURES.get(modifier, ""),
        )
    except ValueError:
        return None


def visual_terms(provider, subject, prior):
    """仅接受达到置信度门槛的结构化结果。用户明确的品名优先。"""
    try:
        guess = provider.discover_terms(subject)
    except (StudioError, ValueError, OSError):
        return prior, "视觉识别不可用，沿用本地判断"
    if not guess:
        return prior, "视觉识别置信度不足"
    category = category_for(guess.category) or guess.category
    if prior and category != prior.category:
        if guess.category == prior.term("jd") and prior.modifier:
            return SearchTerms(
                category=prior.category, modifier=prior.modifier, english=guess.english
            ), "视觉识别与用户指定特征"
        return prior, "沿用已识别品类"
    if category != guess.category:
        # 细分品名检索，库中仍沿用统一大类。如“机械键盘”归“键盘”。
        if guess.category.endswith(category):
            modifier = guess.category.removesuffix(category)
            if len(modifier) <= 8 and len(modifier) >= 2:
                guess = SearchTerms(category=category, english=guess.english, modifier=modifier)
            else:
                guess = SearchTerms(category=category, english=guess.english)
        else:
            guess = SearchTerms(category=category, english=guess.english)
    if prior and prior.modifier:
        return SearchTerms(
            category=prior.category,
            english=prior.english or guess.english,
            modifier=prior.modifier,
            english_modifier=prior.english_modifier,
        ), "用户指定特征"
    return guess, "视觉识别"
