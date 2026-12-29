"""平台查询和本地清单使用相同的商品标识。文件名、凭据不属于商品。"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.domain.retrieval.references import category_for

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]{1,80}$")]
ImageRef = Annotated[str, Field(min_length=1, max_length=1600)]


class FileRejected(Exception):
    """本地图片读取失败，仅携带固定原因码。"""


class CatalogProduct(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, frozen=True)

    platform: str = Field(default="local", pattern=r"^[a-z0-9_-]{1,32}$")
    product_id: Identifier
    sku_id: Identifier | None = None
    title: str = Field(min_length=1, max_length=100)
    category: str = Field(min_length=1, max_length=32)
    brand: str = Field(default="", max_length=80)
    source: str = Field(default="", max_length=200)
    license: str = Field(default="", max_length=200)

    @property
    def listing_id(self) -> str:
        # 单个字段不允许冒号。不同平台、不同规格即使使用相同编号也可区分。
        return self.product_id + (f":{self.sku_id}" if self.sku_id else "")

    @property
    def key(self) -> str:
        return f"{self.platform}:{self.listing_id}"

    @property
    def kind(self) -> str:
        return category_for(self.category) or self.category


class ProductRecord(CatalogProduct):
    """一行商品或 SKU 对应一批主图与详情图。具体读取范围由每个来源单独校验。"""

    approved: bool
    main_images: list[ImageRef] = Field(default_factory=list)
    detail_images: list[ImageRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_image(self):
        if not (self.main_images or self.detail_images):
            raise ValueError("需要主图或详情图")
        return self
