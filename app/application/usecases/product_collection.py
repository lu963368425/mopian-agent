"""按商品链接或归档逐个取材，沿用同一套 CatalogImporter、队列和发布事务。"""

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from PIL import Image
from pydantic import ValidationError

from app.application.usecases.catalog_import import CatalogImporter
from app.domain.catalog.catalog import FileRejected, ProductRecord


class Page(Protocol):
    note: str

    def record(
        self, category: str, main_limit: int, detail_limit: int, approved: bool
    ) -> ProductRecord: ...
    def extra(self) -> dict: ...


class Source(Protocol):
    def page(self, address: str | Path) -> Page: ...
    def photo(self, platform: str, url: str) -> Image.Image: ...


def collect(
    importer: CatalogImporter,
    entries: Iterable[tuple[Source, str | Path]],
    *,
    approved: bool,
    category="",
    main_limit=3,
    detail_limit=6,
    emit=None,
):
    products = []
    reader = None
    platform = ""

    def rows():
        nonlocal reader, platform
        for n, (reader, address) in enumerate(entries, 1):
            try:
                page = reader.page(address)
                record = page.record(category, main_limit, detail_limit, approved=approved)
            except FileRejected as exc:
                yield n, None, str(exc)
                continue
            except (ValidationError, TypeError, ValueError, RecursionError):
                yield n, None, "invalid_product"
                continue
            platform = record.platform
            info = {
                "row": n,
                "platform": platform,
                "product_id": record.product_id,
                "sku_id": record.sku_id,
                "title": record.title,
                "category": record.kind,
                "brand": record.brand,
                "source": record.source,
                "main": len(record.main_images),
                "detail": len(record.detail_images),
                "notice": page.note
                or (
                    "no_main_images"
                    if not record.main_images
                    else "no_detail_images"
                    if not record.detail_images
                    else ""
                ),
            }
            products.append(info)
            if emit:
                emit({"status": "product", **info, **page.extra()})
            yield n, record, ""

    def load(url):
        return reader.photo(platform, url)

    report = importer.run(rows(), load, emit)
    return {**report.model_dump(), "products": products}
