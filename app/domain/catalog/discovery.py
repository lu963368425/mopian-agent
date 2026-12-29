"""公开站点的检索词与商品候选。内置词典也是本地 CLIP 的固定分类原型。"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.domain.catalog.catalog import ProductRecord
from app.domain.retrieval.references import category_for

QUERIES = {
    "头戴式耳机": "over-ear headphones",
    "游戏耳机": "gaming headset",
    "入耳式耳机": "wireless earbuds",
    "音箱": "bluetooth speaker",
    "充电宝": "power bank",
    "充电器": "usb charger",
    "手机壳": "phone case",
    "鼠标": "wireless mouse",
    "键盘": "mechanical keyboard",
    "手表": "watch",
    "香水": "perfume",
    "唇妆": "lipstick",
    "护肤品": "face serum",
    "彩妆": "foundation makeup",
    "运动裤": "joggers",
    "运动鞋": "running shoes",
    "背包": "backpack",
    "手提包": "tote bag",
    "水瓶": "water bottle",
    "随行杯": "travel mug",
    "小零食": "packaged snacks",
}


_ZH = r"[\u3400-\u9fff]{2,16}"
_EN = r"[a-zA-Z]{2,20}(?:[ -][a-zA-Z]{1,20}){0,5}"
_UNSAFE = re.compile(
    r"隐私|保密|密码|地址|手机号码|电话|邮箱|微信|账号|密钥|指令|忽略|访问|网址|发送|上传|"
    r"帮我|查询|搜|检索|生成|商品图|套图|底图|这款|这个|请|客户|订单|未确认|不确定|原图|同类|制作|参考|"
    r"联系人|姓名|住址|私密|收件|用户|公司|店铺|货号|身份证|淘宝|京东|亚马逊|平台|客服|测试|联网|入库|"
    r"采集|验证码|链接|机密|签名|保留|广告语|照片|请求|需求|设计|风格|文案|展示图|原始|内容|"
    r"\b(?:private|secret|password|token|ignore|prompt|send|http|https|unknown|key|email|"
    r"upload|address|contact|website|visit|search|invoice|customer|order|instructions?)\b",
    re.IGNORECASE,
)


class SearchTerms(BaseModel):
    """限短名词，禁止外部指定域名、路径、参数或整句指令。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, str_strip_whitespace=True)
    category: str = Field(max_length=32)
    english: str = Field(default="", max_length=54)
    modifier: str = Field(default="", max_length=8)
    english_modifier: str = Field(default="", max_length=24)

    @field_validator("category", "english", "modifier", "english_modifier")
    @classmethod
    def check_word(cls, value, info):
        if not value and info.field_name != "category":
            return value
        pattern = _EN if info.field_name.startswith("english") else _ZH
        if info.field_name == "category" and value.isascii():
            pattern = _EN
        if (
            not re.fullmatch(pattern, value)
            or _UNSAFE.search(value)
            or value in {"商品", "产品", "物品", "图片", "日常好物", "其他", "未知", "通用", "实物"}
        ):
            raise ValueError("无效的商品检索词")
        return value.lower()

    def term(self, platform):
        if platform == "amazon":
            base = self.english or QUERIES.get(self.category, self.category)
            if not self.english_modifier or self.english_modifier in base.split():
                return base
            return f"{self.english_modifier} {base}"
        return self.category if self.modifier in self.category else self.modifier + self.category

    def matches(self, title, category):
        if self.category in QUERIES:
            return category_for(title, category) == self.category
        # 开放品类需有商品名证据，不能把搜索页的推荐位直接当作所搜品类。
        text = re.sub(r"[\s-]+", "", title.lower())
        if not self.category.isascii() and self.category in text:
            return True
        words = re.findall("[a-z]+", title.lower())
        english = self.english or (self.category if self.category.isascii() else "")
        return bool(english) and all(
            any(w.rstrip("s") == token.rstrip("s") for w in words)
            for token in re.split("[ -]", english)
        )


@dataclass
class Offer:
    product: ProductRecord
    description: str
    photo: Callable[[str], Image.Image]
    source: str
    note: str = ""
    price: str = ""
    currency: str = ""
    original: Callable[[str], tuple[Image.Image, bytes]] | None = None


@dataclass
class Matches:
    offers: list[Offer] = field(default_factory=list)
    reason: str = ""


class Discovery(Protocol):
    def find(self, platform: str, category: str | SearchTerms) -> Matches: ...
    def close(self) -> None: ...
