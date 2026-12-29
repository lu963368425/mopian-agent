"""参考商品只提供设计信号，不是待售商品的事实来源。"""

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from PIL import Image
from pydantic import BaseModel, Field

from app.domain.catalog.snacks import SNACK, snack_type
from app.domain.design.art import ArtStudy


class Sample(BaseModel):
    store: str
    title: str
    url: str
    position: Literal["居左", "居中", "居右"]
    span: int
    tone: str
    color: str
    writing: str
    copy_source: str
    ocr_lines: int
    role: Literal["展示图", "主图", "详情图", "图集辅图"] = "展示图"
    library: Literal["subject", "design"] | None = None
    similarity: float | None = Field(default=None, ge=-1, le=1)
    demo: bool = False
    design_quality: float | None = Field(default=None, ge=0, le=1)


class IngestionReport(BaseModel):
    mysql: int = 0
    subject: int = 0
    design: int = 0
    duplicate: int = 0
    filtered: int = 0
    failed: int = 0
    pending: int = 0

    def summary(self):
        parts = [f"主体入库 {self.subject}", f"设计入库 {self.design}"]
        if self.mysql:
            parts.insert(0, f"MySQL 同步 {self.mysql} 张")
        for label, value in (
            ("重复", self.duplicate),
            ("过滤", self.filtered),
            ("失败", self.failed),
            ("待处理", self.pending),
        ):
            if value:
                parts.append(f"{label} {value}")
        return " · ".join(parts)


class PlatformReport(BaseModel):
    platform: str
    status: Literal["ready", "partial", "empty", "unavailable"]
    candidates: int = 0
    message: str = ""
    query: str = ""
    compared: int = 0
    rejected: int = 0
    encoder: str = ""
    ingestion: IngestionReport | None = None


class Study(BaseModel):
    status: Literal["ready", "unknown", "empty", "unavailable"]
    category: str = ""
    message: str = ""
    candidates: int = 0
    samples: list[Sample] = Field(default_factory=list)
    layout: Literal["center", "right", "left"] = "center"
    close_up: bool = False
    lighting: str = ""
    copy_type: str = ""
    composition: str = ""
    visual: str = ""
    writing: str = ""
    art: ArtStudy | None = None
    visual_ranked: bool = False
    ocr: bool = False
    platforms: list[PlatformReport] = Field(default_factory=list)


@dataclass(frozen=True)
class Product:
    store: str
    title: str
    url: str
    description: str
    images: tuple[str, ...]
    details: tuple[str, ...] = ()
    gallery: tuple[str, ...] = ()
    platform: Literal["taobao", "jd", "amazon"] | None = None
    listing_id: str = ""


class ImageSearch(Protocol):
    def search(self, subject: Image.Image) -> tuple[list[Product], list[PlatformReport]]: ...
    def photos(self, urls: list[str]) -> dict[str, Image.Image]: ...


class Catalog(Protocol):
    def find(self, category: str) -> list[Product]: ...
    def photos(self, urls: list[str]) -> dict[str, Image.Image]: ...


# 只用商品名和已识别品类分流。对外发固定的品类路径，不拼接对话、图片或文件名。
KEYWORDS = {
    "入耳式耳机": r"耳塞|入耳|耳豆|耳挂|蓝牙豆|earbuds?|earphones?|airpods|tws",
    "游戏耳机": r"游戏耳机|电竞耳机|gaming headset",
    "头戴式耳机": r"耳机|耳麦|头戴|headphones?|headset",
    "音箱": r"音箱|音响|扬声器|speaker",
    "充电宝": r"充电宝|移动电源|power ?bank",
    "充电器": r"充电头|充电器|charger",
    "手机壳": r"手机壳|手机套|phone case|iphone.*case",
    "鼠标": r"鼠标|mouse",
    "键盘": r"键盘|keyboard",
    "手表": r"手表|腕表|watch",
    "香水": r"香水|香氛|perfume|fragrance",
    "唇妆": r"口红|唇(膏|彩|蜜|釉|油|膜)|lipstick|lip balm|lip gloss",
    "护肤品": r"护肤|面霜|防晒|精华|乳液|洗面奶|洁面|化妆水|serum|cleanser|skincare|moisturizer",
    "彩妆": r"彩妆|化妆品|美妆|粉底|腮红|眼影|眉笔|makeup|mascara",
    "运动裤": r"瑜伽裤|运动裤|紧身裤|leggings|\b(?:joggers|sweatpants)\b",
    "运动鞋": r"球鞋|跑鞋|运动鞋|休闲鞋|板鞋|鞋子|^鞋$|sneakers?|shoes?",
    "背包": r"背包|双肩包|书包|backpack|rucksack",
    "手提包": r"手提包|托特包|手袋|购物袋|tote|handbag",
    "水瓶": r"水瓶|水壶|保温瓶|运动瓶|water bottle",
    "随行杯": r"水杯|随行杯|咖啡杯|马克杯|保温杯|吸管杯|杯子|吨吨杯|^杯$|tumbler|mug|cup",
    SNACK: r"零食|休闲食品|\bsnacks?\b",
}


def category_for(*names: str):
    for name in names:
        for category, pattern in KEYWORDS.items():
            if name == category or re.search(pattern, name, re.IGNORECASE):
                return category
        if snack_type(name).kind:
            return SNACK
    return ""
