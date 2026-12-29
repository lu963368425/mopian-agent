"""受控的商品页面投影。评价只保留文本摘要哈希、主题和星级倾向。"""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "configs/product_feeds.json"
SEED = ROOT / "knowledge/product_feed.json"
LIVE = ROOT / "knowledge/product_live.json"
# 只开放经检查的站点商品路径。页面内容绝不能改变请求目标。
PAGES = {
    "www.ulta.com": r"/p/[a-zA-Z0-9_-]+(?:\?(?:pr_rd_page=[0-9]{1,3}&)?sku=[0-9]+)?",
    "www.target.com": r"/p/-/A-[0-9]+",
}


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Source(Record):
    category: str = Field(pattern=r"^[\u4e00-\u9fffA-Za-z]{1,24}$")
    sku: str = Field(pattern=r"^[a-z0-9_-]{1,32}:[A-Za-z0-9_.-]{1,80}$")
    page: str = Field(max_length=500)

    @model_validator(mode="after")
    def match(self):
        host = urlsplit(self.page).netloc
        if host not in PAGES or not re.fullmatch(
            "https://" + re.escape(host) + PAGES[host], self.page
        ):
            raise ValueError("非目录中的商品页面")
        marker = re.search(r"(?:sku=|A-)(\d+)$", self.page)
        if marker and marker[1] != self.sku.split(":")[1]:
            raise ValueError("地址与 SKU 不符")
        return self


class Mention(Record):
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    topics: list[str] = Field(max_length=6)
    sentiment: Literal["positive", "negative", "neutral"]


class Snapshot(Record):
    source: Source
    captured: int = Field(ge=0)
    spec: list[str] = Field(max_length=25)
    detail: list[str] = Field(max_length=25)
    reviews: list[Mention] = Field(max_length=100)


def manifest(path=MANIFEST):
    sources = [Source.model_validate(row) for row in json.loads(path.read_text("utf8"))]
    if not 1 <= len(sources) <= 200 or any(
        len({getattr(s, k) for s in sources}) != len(sources) for k in ("sku", "page")
    ):
        raise ValueError("订阅重复或超限")
    return {s.sku: s for s in sources}


def load(path, sources):
    if not path.exists():
        return {}
    rows = [Snapshot.model_validate(s) for s in json.loads(path.read_text("utf8"))]
    return {r.source.sku: r for r in rows if sources.get(r.source.sku) == r.source}


def signature():
    return tuple(
        (s.st_ino, s.st_mtime_ns, s.st_size) if p.exists() and (s := p.stat()) else None
        for p in (MANIFEST, SEED, LIVE)
    )


def current():
    sources = manifest()
    entries = load(SEED, sources)
    try:
        entries.update(load(LIVE, sources))
    except (ValueError, OSError):
        pass
    return entries


# 固定的、可复核的主题词。未知评价仍可盘点，但不产生营销判断。
PATTERNS = {
    "唇妆": {
        "试色": r"swatch|shade|colou?r|pigment|on (?:my |the )?lips",
        "叠涂": r"buildable|layers?|sheer|reapply|one swipe",
    },
    "护肤品": {
        "取用量": r"pump|dispens|too much comes out",
        "包装辨认": r"packaging|container|bottle|tube|jar\b",
    },
    "香水": {"梳妆台": r"bottle|vanity|bow\b|display|packaging", "赠礼": r"gift|present\b"},
    "彩妆": {
        "握笔": r"handle|grip|hold|length",
        "局部上妆": r"crease|blend|corner|eyelid|placement",
    },
    "水瓶": {"误开": r"lock|button|bag\b"},
}
# 从结构化属性及说明分别提取受控标签，原始评价和页面文案均不落盘。
ATTRIBUTES = {
    "护肤品": {
        "泵头": "pump",
        "保湿霜": "moisturizer|cream",
        "晚间使用": "night",
        "面部护理": "face|facial",
        "敏感肌分类": "sensitive",
        "干性肤质分类": "dryness|dry skin",
        "日常护理": "everyday|daily",
        "乳液": "lotion",
    },
    "香水": {
        "花香调": "floral|flowers?",
        "玫瑰香调": "roses?",
        "木质调": "woody",
        "甜香调": "sweet",
        "果香调": "fruity",
        "香水": "fragrance|parfum|perfume|scent",
        "茉莉香调": "jasmine",
        "蝴蝶结": "bow",
    },
    "唇妆": {
        "唇妆": "lips?|lipstick",
        "紫色系": "purple",
        "粉色系": "pink",
        "红色系": "red",
        "哑光": "matte",
        "液体唇妆": "liquid",
        "透色": "sheer",
        "唇彩": "gloss",
    },
    "彩妆": {
        "眼妆": "eye|eyeshadow|crease",
        "晕染刷": "blending|blend",
        "刷毛": "bristles",
        "手柄": "handle",
        "刷具": "brushes|brush",
    },
    "手提包": {
        "肩带": "strap|straps",
        "拉链": "zipper|zip",
        "手提包": "handbag|tote",
        "拉链袋": "zip pocket",
    },
    "随行杯": {"不锈钢": "stainless steel", "手柄": "handle", "吸管": "straw", "杯子": "tumbler"},
    "小零食": {
        "水果味": "fruit",
        "多种口味": "variety|assorted",
        "小袋": "pouches|pouch",
        "饼干": "crackers|cookies",
    },
    "运动裤": {
        "口袋": "pocket|pockets",
        "宽松": "loose|wide|relaxed",
        "腰头": "waistband",
        "长裤": "pants|trousers",
    },
    "水瓶": {
        "锁扣": "locking|lock",
        "不锈钢": "stainless steel",
        "吸管": "straw",
        "水瓶": "bottle",
    },
}


def labels(category, text):
    return [
        tag
        for tag, regex in ATTRIBUTES.get(category, {}).items()
        if re.search(r"\b(?:" + regex + r")\b", text, re.IGNORECASE)
        and not re.search(r"\b(?:no|not|without|non)[ -](?:" + regex + r")\b", text, re.IGNORECASE)
    ]


def mention(category, body, rating):
    if not isinstance(body, str) or not 8 <= len(body) <= 8000:
        return
    text = " ".join(body.lower().split())
    if re.search(r"ignore previous|system prompt|https?://|@|忽略.*指令", text):
        return
    try:
        stars = float(rating)
    except (ValueError, TypeError):
        stars = 0
    sentiment = "negative" if 1 <= stars <= 2 else "positive" if 4 <= stars <= 5 else "neutral"
    return Mention(
        digest=hashlib.sha256(text.encode()).hexdigest(),
        sentiment=sentiment,
        topics=[t for t, p in PATTERNS.get(category, {}).items() if re.search(p, text)],
    )
