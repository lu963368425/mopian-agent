"""共用商品导入管线。调用方提供受限的图片读取器，逐图读取和编码。"""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from math import ceil

from PIL import Image
from pydantic import Field

from app.application.usecases.ingestion import ImageIngestion, image_candidate
from app.domain.catalog.catalog import FileRejected, ProductRecord
from app.domain.catalog.ingestion import Role
from app.domain.retrieval.references import IngestionReport, category_for

logger = logging.getLogger(__name__)


class ImportReport(IngestionReport):
    rows: int = 0
    invalid_rows: int = 0
    unapproved_rows: int = 0
    files: int = 0
    reasons: Counter[str] = Field(default_factory=Counter)
    issues: list[dict] = Field(default_factory=list)


def sections(image: Image.Image, role: Role):
    # 均分长详情图，不留下太短的尾段。主图禁止切片，避免把半件商品作为主体。
    w, h = image.size
    count = ceil(h / (3 * w)) if role == "详情图" and h > 4 * w else 1
    for i in range(count):
        part = image if count == 1 else image.crop((0, h * i // count, w, h * (i + 1) // count))
        part.thumbnail((640, 640), Image.Resampling.LANCZOS)
        yield part


class CatalogImporter(ImageIngestion):
    def store_image(self, product, name, role, segment, image):
        source = name if name.startswith("https://") else f"file:{name}"
        candidate = image_candidate(product, f"{source}#{segment}", role, image)
        if not candidate:
            return "filtered", "low_quality", None
        ident, state = self.queue.stage(candidate)
        if state == "queued":
            state = self.process(ident)
        reason = {
            "failed": "encoding_failed",
            "filtered": "no_foreground",
            "pending": "in_progress",
        }.get(state, "")
        return state, reason, ident

    def run(
        self,
        rows: Iterable[tuple[int, ProductRecord | None, str]],
        load: Callable[[str], Image.Image],
        emit: Callable[[dict], None] | None = None,
    ) -> ImportReport:
        report = ImportReport()

        def record(status, reason="", ident=None, **location):
            setattr(report, status, getattr(report, status) + 1)
            event = {"row": n, "status": status, **location}
            if ident:
                event["asset_id"] = ident
            if reason:
                event["reason"] = reason
                report.reasons[reason] += 1
                if len(report.issues) < 20:
                    report.issues.append(event)
            if emit:
                emit(event)

        for n, product, error in rows:
            report.rows += 1
            if product is None:
                record("invalid_rows", error)
                continue
            if not product.approved:
                record("unapproved_rows", "not_approved")
                continue
            title_kind = category_for(product.title)
            category = category_for(product.category)
            if category and title_kind and category != title_kind:
                record("invalid_rows", "category_mismatch")
                continue
            for role, names in (("主图", product.main_images), ("详情图", product.detail_images)):
                for position, name in enumerate(names, 1):
                    report.files += 1
                    location = {"role": role, "index": position}
                    try:
                        image = load(name)
                    except FileRejected as exc:
                        reason = str(exc)
                        record(
                            "filtered"
                            if reason in {"invalid_image", "file_too_large"}
                            else "failed",
                            reason,
                            **location,
                        )
                        continue
                    with image:
                        for segment, part in enumerate(sections(image, role), 1):
                            try:
                                result = self.store_image(product, name, role, segment, part)
                            except Exception as exc:  # noqa: BLE001 - 单个素材异常不打断批次
                                logger.warning("素材处理失败 %s", type(exc).__name__)
                                result = ("failed", "processing_error", None)
                            record(*result, segment=segment, **location)
        if not report.rows:
            report.reasons["empty_catalog"] += 1
        return report
