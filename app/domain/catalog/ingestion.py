"""采集来源与持久化任务。普通图片上传和模型参数没有这个入口。"""

from dataclasses import dataclass
from typing import Literal, Protocol

from app.domain.catalog.catalog import CatalogProduct
from app.domain.retrieval.visual import Asset, Vectors

Role = Literal["主图", "详情图", "图集辅图"]


@dataclass(frozen=True)
class Candidate:
    product: CatalogProduct
    role: Role
    source_key: str
    digest: str
    signature: bytes
    ratio: float
    png: bytes

    @property
    def asset(self) -> Asset:
        space = "subject" if self.role == "主图" else "design"
        return Asset(
            space,
            f"market:{space}:{self.digest}",
            self.product.key,
            self.product.kind,
            self.product.title,
        )


@dataclass(frozen=True)
class Work:
    token: str
    asset: Asset
    png: bytes


class IngestionQueue(Protocol):
    def stage(self, candidate: Candidate) -> tuple[str, str]: ...
    def claim(self, ident: str) -> Work | None: ...
    def publish(self, work: Work, vectors: Vectors, jpeg: bytes) -> bool: ...
    def fail(self, work: Work, reason: str, *, rejected: bool = False) -> None: ...
