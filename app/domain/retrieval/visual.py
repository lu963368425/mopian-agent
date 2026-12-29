"""图片向量检索端口。每个 key 固定用途、编码器和预处理版本。"""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from PIL import Image

from app.domain.design.models import Style

Space = Literal["subject", "design"]
SPACES = {"subject": "商品主体库", "design": "商品设计库"}
Vectors = dict[str, np.ndarray]


@dataclass(frozen=True)
class Asset:
    space: Space
    asset_id: str
    product_id: str
    category: str
    title: str
    demo: bool = False


@dataclass(frozen=True)
class Hit:
    asset: Asset
    score: float
    jpeg: bytes
    encoder: str
    clip_cosine: float | None = None
    design_quality: float | None = None


class DesignTextEncoder(Protocol):
    """设计知识卡和用户需求必须使用同一版本、同一向量空间。"""

    version: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class ImageEmbedder(Protocol):
    def embed(self, space: Space, image: Image.Image, style: Style | None = None) -> Vectors: ...


class ImageVectorIndex(Protocol):
    def counts(self) -> dict[str, int]: ...
    def upsert(self, asset: Asset, vectors: Vectors, jpeg: bytes) -> None: ...
    def remove(self, space: Space, asset_id: str) -> None: ...
    def search(
        self,
        space: Space,
        vectors: Vectors,
        category: str,
        limit: int,
        minimum: float,
        *,
        same_category: bool = False,
    ) -> list[Hit]: ...
