"""本地清单和平台素材共用质量筛选、指纹、持久化任务与向量发布。这里不访问网络。"""

import io
import logging
from hashlib import sha256

import numpy as np
from PIL import Image

from app.application.retrieval.library import UnsuitableSubject, VisualLibrary
from app.domain.catalog.catalog import CatalogProduct
from app.domain.catalog.ingestion import Candidate, IngestionQueue, Role
from app.domain.design.ports import ProductVision
from app.domain.retrieval.references import IngestionReport, Product, category_for

logger = logging.getLogger(__name__)


def acceptable(image: Image.Image):
    # 下载层已限制原始字节和像素。此处再剔除窄条、空白、极低对比和缺乏细节的画面。
    w, h = image.size
    if min(w, h) < 160 or max(w, h) > 640 or max(w, h) > 4 * min(w, h):
        return False
    rgb = np.asarray(image.resize((96, 96)), dtype=np.float32)
    if rgb.std(axis=(0, 1)).max() < 9:
        return False
    dx = np.abs(np.diff(rgb, axis=1)).max(axis=2)
    dy = np.abs(np.diff(rgb, axis=0)).max(axis=2)
    return np.count_nonzero(dx > 15) + np.count_nonzero(dy > 15) >= 60


def candidate(product: Product, url, role, image, category):
    if not product.listing_id or not product.platform or image is None:
        return None
    links = {"主图": product.images, "详情图": product.details, "图集辅图": product.gallery}
    if url not in links.get(role, ()) or (role != "主图" and url in product.images):
        return None
    kind = category_for(product.title)
    if kind and category and kind != category:
        return None
    record = CatalogProduct(
        platform=product.platform,
        product_id=product.listing_id,
        title=product.title[:100],
        category=kind or category or "未确认",
    )
    return image_candidate(record, url, role, image)


def image_candidate(product: CatalogProduct, source: str, role: Role, image: Image.Image):
    # 透明图以白底可见像素比较重复度。主体编码仍保留原图的透明轮廓。
    transparent = image.mode == "RGBA" and image.getchannel("A").getextrema()[0] < 255
    if transparent:
        rgb = Image.new("RGB", image.size, "white")
        rgb.paste(image, mask=image.getchannel("A"))
    else:
        rgb = image.convert("RGB")
    if not acceptable(rgb):
        return None
    # 从规范化像素而非压缩文件、URL 或商品标题计算身份。重新编码不带原始元数据。
    pixels = rgb.tobytes()
    digest = sha256(f"{image.width}x{image.height}:".encode() + pixels).hexdigest()
    buf = io.BytesIO()
    if transparent and role == "主图":
        normalized = Image.frombytes("RGBA", image.size, image.tobytes())
    else:
        normalized = Image.frombytes("RGB", image.size, pixels)
    normalized.save(buf, "PNG", compress_level=2)
    return Candidate(
        product,
        role,
        sha256(source.encode()).hexdigest(),
        digest,
        rgb.resize((16, 16), Image.Resampling.BOX).tobytes(),
        image.width / image.height,
        buf.getvalue(),
    )


class ImageIngestion:
    def __init__(self, queue: IngestionQueue, library: VisualLibrary, vision: ProductVision):
        self.queue = queue
        self.library = library
        self.vision = vision

    def process(self, ident: str):
        work = self.queue.claim(ident)
        if not work:
            return "pending"
        try:
            with Image.open(io.BytesIO(work.png), formats=("PNG",)) as photo:
                vectors, jpeg = self.library.prepare(work.asset, photo, self.vision)
            if self.queue.publish(work, vectors, jpeg):
                return work.asset.space
            return "pending"
        except UnsuitableSubject:
            self.queue.fail(work, "no_foreground", rejected=True)
            return "filtered"
        except Exception as exc:  # noqa: BLE001 - 保存可重试状态，不记录素材、请求或凭据
            logger.warning("素材编码失败 %s", type(exc).__name__)
            self.queue.fail(work, "encode_or_commit")
            return "failed"


class MarketIngestion(ImageIngestion):
    def __init__(self, queue, library, vision, allowed):
        super().__init__(queue, library, vision)
        self.allowed = frozenset(allowed)

    def collect(self, batch, pictures, step):
        reports = {r.platform: r for r in batch.reports}
        queued = {}
        for product, url, role in batch.gallery:
            report = reports.get(product.store)
            if product.platform not in self.allowed or report is None:
                continue
            if report.ingestion is None:
                report.ingestion = IngestionReport()
            counts = report.ingestion
            if url not in pictures:
                counts.failed += 1
                continue
            try:
                item = candidate(product, url, role, pictures[url], batch.category)
                if item is None:
                    counts.filtered += 1
                    continue
                ident, state = self.queue.stage(item)
                if state == "queued" and ident not in queued:
                    queued[ident] = counts
                    continue
                if state == "queued":
                    state = "duplicate"
                setattr(counts, state, getattr(counts, state) + 1)
            except Exception as exc:  # noqa: BLE001 - 单图写入失败不影响后续素材或展示
                counts.failed += 1
                logger.warning("平台素材采集失败 %s", type(exc).__name__)
        for i, (ident, counts) in enumerate(queued.items(), 1):
            if step:
                step(26 + 4 * i // len(queued), f"正在向量化平台商品图 {i}/{len(queued)}")
            try:
                state = self.process(ident)
                setattr(counts, state, getattr(counts, state) + 1)
            except Exception as exc:  # noqa: BLE001 - 租约到期后可从本地恢复
                logger.warning("平台素材任务中断 %s", type(exc).__name__)
                counts.failed += 1
