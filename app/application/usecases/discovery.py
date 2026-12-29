"""按双库实际召回量补充同类参考。下载一次，当前轮分析和持久化共用规范化画面。"""

import logging
from contextlib import closing
from dataclasses import dataclass
from functools import partial

import numpy as np
from PIL import Image

from app.application.harness.trace import measured
from app.application.retrieval.research import Candidates
from app.application.tools.product_tools import PLATFORMS
from app.application.usecases.catalog_import import CatalogImporter, sections
from app.application.usecases.ingestion import acceptable
from app.domain.catalog.catalog import FileRejected
from app.domain.catalog.discovery import QUERIES, Discovery, SearchTerms
from app.domain.retrieval.references import IngestionReport, PlatformReport, Product

logger = logging.getLogger(__name__)
MIN_SUBJECTS = 2
MIN_DESIGNS = 2


def coverage(hits, category):
    subjects = set()
    designs = set()
    for hit in hits:
        asset = hit.asset
        if asset.demo or not category or asset.category != category:
            continue
        if asset.space == "subject":
            subjects.add(asset.product_id)
        elif asset.space == "design":
            designs.add(asset.asset_id)
    return len(subjects), len(designs)


def enough(hits, category):
    subjects, designs = coverage(hits, category)
    return subjects >= MIN_SUBJECTS and designs >= MIN_DESIGNS


def reason_text(code):
    return {
        "robots_denied": "站点规则限制自动访问",
        "robots_unavailable": "无法确认站点访问规则",
        "access_challenge": "站点要求验证",
        "redirect": "页面发生跳转",
        "http_403": "站点拒绝访问",
        "http_429": "站点限流",
        "timeout": "检索超时",
        "network_error": "站点连接失败",
        "no_product_images": "未取得商品图",
    }.get(code, "站点暂不可用" if code else "未找到同类商品")


@dataclass
class Frame:
    role: str
    url: str
    number: int
    image: Image.Image
    rgb: Image.Image
    original: bytes | None


def frames(offer, stats, keep_original):
    # 原文件最多保留一件商品，当前轮一律用缩略图。
    for role, urls in (
        ("主图", offer.product.main_images),
        ("详情图", offer.product.detail_images),
    ):
        kept = 0
        for url in urls:
            try:
                if keep_original and offer.original:
                    image, raw = offer.original(url)
                else:
                    image, raw = offer.photo(url), None
                with image:
                    if role == "详情图" and image.height > 4 * image.width:
                        raw = None
                    for n, part in enumerate(sections(image, role), 1):
                        rgb = Image.new("RGB", part.size, "white")
                        rgb.paste(part, mask=part.getchannel("A") if part.mode == "RGBA" else None)
                        if not acceptable(rgb):
                            stats.filtered += 1
                            continue
                        yield Frame(role, url, n, part.copy(), rgb, raw)
                        kept += 1
                        if kept >= 4:
                            break
            except (FileRejected, ValueError, OSError):
                stats.failed += 1
            if kept >= 4:
                break


class DiscoverProducts:
    def __init__(
        self, source: Discovery, importer: CatalogImporter | None, allowed, matcher, store=None
    ):
        self.source = source
        self.importer = importer
        self.allowed = allowed
        self.matcher = matcher
        self.store = store
        self.signatures = []

    def _duplicate(self, frame):
        sig = np.asarray(frame.rgb.resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
        aspect = frame.rgb.width / frame.rgb.height
        for ratio, previous in self.signatures:
            if abs(aspect / ratio - 1) <= 0.03 and np.abs(sig - previous).mean() <= 3:
                return True
        self.signatures.append((aspect, sig))
        return False

    @measured("retrieval.persist")
    def _persist(self, offer, record, selected, stats, notes):
        keys = [None] * len(selected)
        if self.store:
            try:
                keys = self.store.save(offer, record, selected)
                stats.mysql += len(keys)
            except Exception as exc:  # noqa: BLE001 - 不让仅写向量的结果掩盖 MySQL 缺失
                logger.warning("MySQL 商品提交失败 %s", type(exc).__name__)
                stats.failed += len(selected)
                notes.append("MySQL 不可用，本商品仅用于当轮参考")
                return
        for frame, key in zip(selected, keys, strict=True):
            try:
                state, _, ident = self.importer.store_image(
                    record, frame.url, frame.role, frame.number, frame.image
                )
                if key:
                    self.store.mark(key, state, ident)
            except Exception as exc:  # noqa: BLE001 - 单图故障允许后续增量重试
                logger.warning("自动采集写入失败 %s", type(exc).__name__)
                state = "failed"
            setattr(stats, state, getattr(stats, state) + 1)

    @measured("retrieval.platform")
    def _platform(self, batch, platform, report, step, terms):
        can_store = self.importer is not None and platform in self.allowed
        stats = IngestionReport()
        if can_store:
            report.ingestion = stats
        report.query = terms.term(platform)
        report.encoder = self.matcher.label
        lookup = (
            batch.category
            if batch.category in QUERIES
            and not terms.modifier
            and (not terms.english or terms.english == QUERIES[batch.category])
            else terms
        )
        found = self.source.find(platform, lookup)
        notes = []
        if found.reason:
            notes.append(reason_text(found.reason))
        roles = set()
        for offer in found.offers:
            record = offer.product.model_copy(update={"approved": can_store})
            step(f"正在筛选{report.platform}主图与详情图" + ("并写入双库" if can_store else ""))
            candidates = list(frames(offer, stats, can_store and self.store is not None))
            report.compared += len(candidates)
            matches = self.matcher.compare(candidates)
            # 主图与底图不匹配时，不能依靠相似背景让该商品的详情图入库。
            main_ok = any(f.role == "主图" and m for f, m in zip(candidates, matches, strict=True))
            selected = []
            accepted = []
            for frame, match in zip(candidates, matches, strict=True):
                if not match or (not main_ok and record.main_images):
                    report.rejected += 1
                    stats.filtered += 1
                    continue
                key = f"{frame.url}#{frame.number}"
                if key in batch.pictures or self._duplicate(frame):
                    stats.duplicate += 1
                    continue
                batch.pictures[key] = frame.rgb
                batch.matches[key] = match
                accepted.append(frame)
                selected.append((frame.role, key))
                roles.add(frame.role)
            if not selected:
                continue
            if can_store:
                self._persist(offer, record, accepted, stats, notes)
            item = Product(
                report.platform,
                record.title,
                record.source,
                offer.description,
                tuple(k for role, k in selected if role == "主图"),
                tuple(k for role, k in selected if role == "详情图"),
                platform=platform,
                listing_id=record.listing_id,
            )
            batch.gallery.extend((item, key, role) for role, key in selected)
            report.candidates += 1
            if offer.source not in notes:
                notes.append(offer.source)
            if offer.note and "详情资源受限" not in notes:
                notes.append("详情资源受限")
        if stats.failed:
            notes.append(f"{stats.failed} 张处理失败")
        if roles:
            report.status = "ready" if len(roles) == 2 and not stats.failed else "partial"
            if len(roles) == 1:
                notes.append("仅取得" + next(iter(roles)))
        elif found.reason or stats.failed:
            report.status = "unavailable"
        else:
            report.status = "empty"
        report.message = " · ".join(notes) or "没有符合品类和质量要求的图片"

    @measured("retrieval.discovery")
    def retrieve(self, category, platforms, step, terms=None):
        batch = Candidates(category, market=True, pictures={})
        with closing(self.source):
            if terms is None and category in QUERIES:
                terms = SearchTerms(category=category)
            if not terms or terms.category != category:
                batch.status = "unknown"
                batch.message = "无法确认可搜索的商品品类，已按底图独立设计。"
                return batch
            self.matcher.set_target(terms)
            for i, platform in enumerate(platforms):
                label = PLATFORMS[platform]
                percent = 25 + i * 2
                step(percent, f"正在按「{terms.term(platform)}」检索{label}")
                report = PlatformReport(platform=label, status="unavailable")
                batch.reports.append(report)
                try:
                    self._platform(batch, platform, report, partial(step, percent + 1), terms)
                except Exception as exc:  # noqa: BLE001 - 单平台故障不能取消其他来源
                    logger.warning("公开商品检索失败 %s", type(exc).__name__)
                    report.message = "该平台暂不可用"
                batch.count += report.candidates
                step(
                    percent + 1,
                    f"{label} · {report.message} · {report.encoder} 比对 {report.compared} 张 · 排除 {report.rejected} 张 · {report.candidates} 件可用商品",
                )
        if not batch.gallery and any(r.status == "unavailable" for r in batch.reports):
            batch.status = "unavailable"
            batch.message = "平台未返回可用同类图，已按底图独立设计。"
        return batch
