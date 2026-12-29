"""同类商品召回 → 商品与图像去重 → 视觉重排 → 可解释的设计建议。"""

import io
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageOps

from app.application.agents.agent import SCENE_NAMES
from app.application.design.art import poster_rank
from app.application.harness.trace import measured
from app.application.usecases.ingestion import MarketIngestion
from app.domain.design.models import DesignPlan, Style
from app.domain.retrieval.references import (
    Catalog,
    ImageSearch,
    PlatformReport,
    Product,
    Sample,
    Study,
    category_for,
)
from app.domain.retrieval.visual import SPACES, Hit

logger = logging.getLogger(__name__)


def print_signature(photo):
    """去掉四周白边后比较实际图像，不以向量相近作为同一照片的证明。"""
    image = photo.convert("RGBA")
    image.thumbnail((400, 400))
    canvas = Image.new("RGB", image.size, "white")
    canvas.paste(image, mask=image.getchannel("A"))
    y, x = np.where(np.asarray(canvas).min(axis=2) < 215)
    if x.size < 800:
        return None
    region = canvas.crop((x.min(), y.min(), x.max() + 1, y.max() + 1))
    raster = np.asarray(region.resize((48, 48)), dtype=np.float32)
    if raster.std() > 22 and np.mean(np.abs(np.diff(raster, axis=0))) > 6:
        return region.width / region.height, raster


def same_print(signature, image):
    if signature is None or (other := print_signature(image)) is None:
        return False
    ratio, pixels = signature
    return (
        abs(ratio / other[0] - 1) < 0.045
        and np.abs(pixels - other[1]).mean() < 7
        and np.corrcoef(pixels.ravel(), other[1].ravel())[0, 1] > 0.985
    )


def copy_signal(product: Product, lines):
    # OCR 常包含短商标，不能据此判作海报文案。只输出表达方式，不使用原句。
    visible = [s for s in lines if len(s) >= 5 and s.casefold() not in product.store.casefold()]
    overlay = " ".join(visible)
    if len(overlay) >= 12:
        text, source = overlay, "图片文字"
    elif product.description:
        text, source = product.description, "商品描述"
    else:
        text, source = product.title, "商品标题"
    patterns = {
        "参数说明": r"\d+(?:[.,]\d+)?\s?(?:ml|oz|cm|mm|hrs?|hours?|mah|w|g|kg|%|gb|小时|毫升|克)\b",
        "场景叙述": r"\b(?:life|day|everyday|daily|trip|workout|travel|run|office|commute|home|outdoor|on the go)\b|通勤|出行|日常",
        "设计细节": r"\b(?:fabric|texture|finish|shape|material|design|contour|silhouette|smooth|leather|color|soft|lightweight)\b|质感|曲线|配色",
        "功能卖点": r"\b(?:wireless|battery|protection|waterproof|portable|cancel[l]?ing|comfortable|power|durable|hydrating|adjustable)\b|功能|便携|降噪",
    }
    counts = Counter({k: len(re.findall(p, text, re.IGNORECASE)) for k, p in patterns.items()})
    return (counts.most_common(1)[0][0] if counts.total() else "简短命名"), source


def pixels(image, reading):
    """在缩略图上估算视觉重心及主区域跨度，复杂背景优先使用 Vision 显著区域。"""
    data = np.asarray(image.resize((96, 96)), dtype=float)
    edges = np.concatenate(
        [
            data[:6].reshape(-1, 3),
            data[-6:].reshape(-1, 3),
            data[:, :6].reshape(-1, 3),
            data[:, -6:].reshape(-1, 3),
        ]
    )
    rgb = np.median(edges, axis=0)
    rough = np.median(np.abs(edges - rgb))
    light = rgb @ [0.299, 0.587, 0.114]
    if light < 88:
        tone = "深色高反差"
    elif light > 228 and np.ptp(rgb) < 17 and rough < 10:
        tone = "明亮白底"
    elif rgb[0] - rgb[2] > 14:
        tone = "柔和暖调"
    elif rgb[2] - rgb[0] > 10:
        tone = "清透冷调"
    elif rgb[1] > rgb[0] + 5:
        tone = "自然绿调"
    else:
        tone = "中性柔光"
    y, x = np.nonzero(np.linalg.norm(data - rgb, axis=2) > max(32, rough * 2.6))
    if len(x) < 90 or data.std() < 6:
        return None
    dx, dy = (np.diff(np.percentile(channel, [2, 98]))[0] / 96 for channel in (x, y))
    cx = x.mean() / 96
    box = reading.get("box")
    if box and (rough > 12 or min(dx, dy) > 0.86) and min(box[2:]) > 0.14:
        cx, _, dx, dy = box
    pos = "居中" if 0.428 <= cx <= 0.572 else ("居左" if cx < 0.428 else "居右")
    color = "#{:02x}{:02x}{:02x}".format(*rgb.astype(int))
    return pos, round(max(dx, dy) * 100), tone, color, dx / max(0.05, dy)


def candidate_gallery(products, name="", color=""):
    # 在请求图片前先做关键词排序，品类目录以外的文字永远不发送给站点。
    hints = {
        "头戴": "over-ear",
        "降噪": "anc",
        "无线": "wireless",
        "吸管": "straw",
        "便携": "portable",
        "机械": "mechanical",
        "绿色": "green",
        "蓝色": "blue",
        "黑色": "black",
        "红色": "red",
        "粉色": "pink",
        "白色": "white",
        "灰色": "gray",
    }
    tokens = set(re.findall("[a-z0-9-]{3,}", name.lower()))
    tokens.update(term for word, term in hints.items() if word in name + color)

    def match(product):
        return sum(token in product.title.lower() for token in tokens)

    # 同一店铺取多款时，主图和场景图都参与视觉筛选。
    by_shop = {}
    for p in products:
        by_shop.setdefault(p.store, []).append(p)
    for items in by_shop.values():
        items.sort(key=match, reverse=True)
    products = [p for group in zip_longest(*by_shop.values()) for p in group if p]

    selected = []
    handles = set()
    unique = set()
    for product in products:
        if product.url in handles:
            continue
        handles.add(product.url)
        # 每件取主图和一张辅图。后者更可能带有场景及排版。
        extra = next(
            (
                url
                for url in product.images[1:]
                if re.search("lifestyle|model|scene|use-|campaign", url, re.IGNORECASE)
            ),
            None,
        )
        picks = product.images[:1] + ((extra,) if extra else product.images[1:2])
        for url in picks:
            if url.split("?")[0] in unique:
                continue
            unique.add(url.split("?")[0])
            selected.append((product, url))
        if len(selected) >= 8:
            break
    return selected[:8]


LIGHTING = {
    "明亮白底": "high-key diffused studio lighting, clean pale backdrop",
    "深色高反差": "directional rim light with contrasting shadows and a lit title area",
    "柔和暖调": "warm sandstone palette, soft diagonal afternoon shadows",
    "清透冷调": "cool diffused light, ice blue frosted surfaces",
    "自然绿调": "botanical tones with soft organic shadows",
    "中性柔光": "neutral palette, soft window light and a subtle shadow falloff",
}


def summarize(samples: list[Sample], category, count, subject, readings):
    def common(items):
        counts = Counter(items).most_common(2)
        return counts[0][0], len(counts) == 1 or counts[0][1] > counts[1][1]

    # 纯主体缩略图有固定白边，只有缺少完整画面时才用于判断排版与光线。
    frames = [s for s in samples if s.library != "subject"] or samples
    main = [s for s in frames if s.role in ("主图", "展示图")] or frames
    detail = [s for s in frames if s.role in ("详情图", "图集辅图", "展示图")] or frames
    position, dominant_position = common([s.position for s in main])
    span = round(median(s.span for s in main))
    tone, dominant_tone = common([s.tone for s in detail])
    writing, dominant_copy = common(
        [s.writing for s in detail if s.copy_source == "图片文字"] or [s.writing for s in detail]
    )
    layout = {"居中": "center", "居左": "left", "居右": "right"}[position]
    if not dominant_position or subject.width > subject.height * 1.08:
        layout = "center"
    focus = f"视觉重心以{position}为主" if dominant_position else "视觉重心分布不一"
    style_source = (
        "详情与辅图" if all(s.role in ("详情图", "图集辅图") for s in detail) else "参考图"
    )
    composition = {
        "center": "商品居中，标题区置于上方",
        "right": "商品靠右，左侧留出标题区",
        "left": "商品靠左，右侧留出标题区",
    }[layout]
    return Study(
        status="ready",
        category=category,
        candidates=count,
        samples=samples,
        layout=layout,
        close_up=span >= 70,
        lighting=tone,
        copy_type=writing,
        composition=f"{focus}，主区域跨度中位数约 {span}%。本套{composition}。",
        visual=f"{style_source}以{tone}为主。"
        if dominant_tone
        else f"{style_source}风格多样，选取{tone}作为参考。",
        writing=f"常见写法为{writing}。"
        if dominant_copy
        else f"文案写法多样，选取{writing}作为参考。",
        visual_ranked=any(s.similarity is not None for s in samples)
        or any("distance" in r for r in readings),
        ocr=any("lines" in r for r in readings),
    )


def select_markets(ranked):
    """先保留各平台的主图，再为每个平台补一张详情图或图集辅图，跨店去重。"""
    chosen = []
    sites = list(dict.fromkeys(r[1].store for r in ranked))
    for main in (True, False):
        for site in sites:
            rows = [
                row for row in ranked if row[1].store == site and (row[1].role == "主图") == main
            ]
            for row in sorted(rows, key=lambda r: r[0]):
                if all(np.abs(row[3] - item[3]).mean() > 6 for item in chosen):
                    chosen.append(row)
                    break
    return chosen


def select_hybrid(ranked, market):
    """各路独立排序后轮流选图，避免把不同空间的余弦与平台距离直接比较。"""
    if market:
        ranked = [r for r in ranked if r[1].library] + select_markets(
            [r for r in ranked if not r[1].library]
        )
    groups = {}
    for row in ranked:
        sample = row[1]
        group = sample.library or (sample.store if market else "brand")
        groups.setdefault(group, []).append(row)
    for group, rows in groups.items():
        # 先做组内重排，避免设计库的优质海报在六张限额前被特写挤掉。
        if group == "design":
            rows.sort(key=lambda row: (poster_rank(row[1]), -row[0]))
        else:
            rows.sort(key=lambda row: row[0], reverse=True)
    selected = []
    while any(groups.values()) and len(selected) < 6:
        for rows in groups.values():
            while rows and len(selected) < 6:
                row = rows.pop()
                if all(np.abs(row[3] - s[3]).mean() > 6 for s in selected):
                    selected.append(row)
                    break
    return selected


@dataclass
class Candidates:
    category: str
    count: int = 0
    gallery: list[tuple[Product, str, str]] = field(default_factory=list)
    reports: list[PlatformReport] = field(default_factory=list)
    market: bool = False
    status: str = "empty"
    message: str = "没有找到可用的同类商品，已按底图独立设计。"
    vectors: list[Hit] = field(default_factory=list)
    pictures: dict[str, Image.Image] | None = field(default=None, repr=False)
    matches: dict = field(default_factory=dict, repr=False)

    def empty(self):
        return Study(
            status=self.status,
            category=self.category,
            candidates=self.count,
            platforms=self.reports,
            message=self.message,
        )


class ReferenceSearch:
    def __init__(
        self,
        catalog: Catalog,
        inspect=None,
        markets: ImageSearch | None = None,
        ingestion: MarketIngestion | None = None,
    ):
        self.catalog = catalog
        self.inspect = inspect
        self.markets = markets
        self.ingestion = ingestion

    @measured("retrieval.candidates")
    def retrieve(self, profile, subject, *, market=False, step=None):
        """平台采集只复用本轮的候选，交给模型的仍只有结构化统计。"""
        category = category_for(profile.name, profile.category)
        batch = Candidates(category, market=market)
        try:
            if market:
                hits, batch.reports = self.markets.search(subject)
                batch.count = sum(r.candidates for r in batch.reports)
                for p in hits:
                    batch.gallery.append((p, p.images[0], "主图"))
                    extra = p.details or p.gallery
                    batch.gallery.extend(
                        (p, url, "详情图" if p.details else "图集辅图") for url in extra[:2]
                    )
                if not batch.gallery:
                    if not batch.reports or not all(r.status == "empty" for r in batch.reports):
                        batch.status = "unavailable"
                    batch.message = "图搜没有取得可用图片，已按底图独立设计。"
            elif not category:
                batch.status = "unknown"
                batch.message = "未匹配到支持的品类，已按商品底图设计。可在发送底图时补充商品名。"
            else:
                hits = self.catalog.find(category)
                batch.count = len(hits)
                batch.gallery = [
                    (p, url, "展示图")
                    for p, url in candidate_gallery(hits, profile.name, profile.color)
                ]
        except Exception as exc:  # noqa: BLE001 - 保留制图能力且不记录外部响应
            logger.warning("参考检索不可用 %s", type(exc).__name__)
            batch.status = "unavailable"
            batch.message = "店铺检索暂时不可用，已按底图独立设计。"
        if market and self.ingestion and batch.gallery:
            if step:
                step(25, "正在筛选和去重平台候选图")
            batch.pictures = self._pictures(batch)
            try:
                self.ingestion.collect(batch, batch.pictures, step)
            except Exception as exc:  # noqa: BLE001 - 本地写入异常仍可分析已下载的图片
                logger.warning("平台图片采集异常 %s", type(exc).__name__)
        return batch

    def _pictures(self, batch):
        if batch.pictures is not None:
            return batch.pictures
        source = self.markets if batch.market else self.catalog
        try:
            return source.photos(list(dict.fromkeys(url for _, url, _ in batch.gallery)))
        except Exception as exc:  # noqa: BLE001 - 仍可分析已取得的本地参考
            logger.warning("参考图下载失败 %s", type(exc).__name__)
            return {}

    @measured("retrieval.analysis")
    def analyze(self, batch, subject, folder, step):
        if not batch.gallery and not batch.vectors:
            return batch.empty()
        try:
            study = self._analyze(batch, subject, folder, step)
            study.platforms = batch.reports
            return study
        except Exception as exc:  # noqa: BLE001 - 保留制图能力且不记录外部响应
            logger.warning("参考分析不可用 %s", type(exc).__name__)
            return Study(
                status="unavailable",
                category=batch.category,
                candidates=batch.count,
                message="参考图分析暂时不可用，已按底图独立设计。",
                platforms=batch.reports,
            )

    @staticmethod
    def with_fallback(study, previous):
        if previous:
            study.platforms = previous.platforms
            study.message = "跨平台图搜未取到可用图片。" + (
                "已使用品牌店铺参考。" if study.status == "ready" else study.message
            )
        return study

    def run(self, plan: DesignPlan, subject: Image.Image, folder: Path, step):
        """兼容非对话的 /api/jobs，复用相同的召回和分析实现。"""
        from app.application.harness import active

        run = active.get()
        cp = run.checkpoints if run else None

        def collect(market):
            slot = "job_market" if market else "job_brand"
            saved = cp.load(run, slot, folder) if cp else None
            if saved:
                batch, study = saved
                if study:
                    return study, batch.category
            else:
                batch = (
                    self.retrieve(plan.profile, subject, market=True, step=step)
                    if market
                    else self.retrieve(plan.profile, subject)
                )
                if cp:
                    cp.save(
                        run,
                        slot,
                        "跨平台图搜" if market else "品牌检索",
                        (batch, None),
                        folder,
                        completed=True,
                    )
            study = self.analyze(batch, subject, folder, step)
            if cp:
                cp.save(run, slot, "候选图分析", (Candidates(batch.category), study), folder)
            return study, batch.category

        previous = None
        if self.markets:
            step(25, "正在跨平台以图搜图，获取主图和详情图")
            previous, category = collect(True)
            if previous.status == "ready" or not category:
                return previous
        step(36 if previous else 27, "正在搜索品牌店铺")
        return self.with_fallback(collect(False)[0], previous)

    def _analyze(self, batch, subject, folder, step):
        category, count, reports = batch.category, batch.count, batch.reports
        pairs = []
        for hit in batch.vectors:
            try:
                with Image.open(io.BytesIO(hit.jpeg), formats=("JPEG",)) as thumb:
                    image = thumb.convert("RGB")
            except (OSError, ValueError):
                continue
            space = hit.asset.space
            product = Product(SPACES[space], hit.asset.title, "", "", ())
            pairs.append((product, image, "主图" if space == "subject" else "展示图", hit, None))
        if batch.gallery:
            pictures = self._pictures(batch)
            pairs.extend(
                (p, pictures[url], role, None, batch.matches.get(url))
                for p, url, role in batch.gallery
                if url in pictures
            )
        signature = print_signature(subject)
        pairs = [item for item in pairs if not same_print(signature, item[1])]
        for report in reports:
            if report.status not in ("ready", "partial"):
                continue
            roles = {role for p, _, role, hit, _ in pairs if not hit and p.store == report.platform}
            if not roles:
                report.status = "unavailable"
                report.message = "参考图下载失败"
            elif "主图" not in roles or len(roles) == 1:
                report.status = "partial"
                report.message = report.message or (
                    "仅取得主图" if "主图" in roles else "未取得主图"
                )
        if not pairs:
            return Study(
                status="unavailable",
                category=category,
                candidates=count,
                message="参考图暂时无法读取，已按底图独立设计。",
            )
        step(34 if reports else 39, "正在分析参考图的构图、色调和文案")
        readings = (
            self.inspect(subject, [img for _, img, _, _, _ in pairs])
            if self.inspect
            else [{} for _ in pairs]
        )
        # 个别参考图无法提取特征时，不能把缺失距离当作完全匹配。
        fallback_distance = max((r["distance"] for r in readings if "distance" in r), default=0)
        ranked = []
        for (product, image, role, hit, match), reading in zip(pairs, readings, strict=True):
            features = pixels(image, reading)
            if features is None:
                continue
            position, span, tone, color, ratio = features
            lines = reading.get("lines", [])
            writing, copy_source = copy_signal(product, lines)
            if hit and copy_source == "商品标题":
                copy_source = "素材标题"
            sample = Sample(
                store=product.store,
                url=product.url,
                title=product.title,
                position=position,
                span=span,
                tone=tone,
                color=color,
                writing=writing,
                copy_source=copy_source,
                role=role,
                ocr_lines=len(lines),
                library=hit.asset.space if hit else None,
                similarity=round(hit.clip_cosine if hit.clip_cosine is not None else hit.score, 4)
                if hit
                else round(match.cosine, 4)
                if match
                else None,
                demo=hit.asset.demo if hit else False,
                design_quality=hit.design_quality if hit else match.quality if match else None,
            )
            diff = abs(np.log(max(0.03, ratio) / (subject.width / subject.height)))
            score = (
                reading.get("distance", fallback_distance)
                + min(diff, 2) * 0.12
                + abs(span - 78) * 0.002
            )
            if match:
                similarity = match.cosine
                if match.quality is not None:
                    similarity = 0.65 * similarity + 0.35 * match.quality
                score = 1 - similarity + 0.05 * min(score, 1)
            signature = np.asarray(ImageOps.grayscale(image).resize((20, 20)), dtype=float)
            ranked.append((-hit.score if hit else score, sample, image, signature, reading))
        selected = (
            select_hybrid(ranked, batch.market)
            if batch.vectors
            else select_markets(ranked)
            if reports
            else []
        )
        while not reports and not batch.vectors and ranked and len(selected) < 3:
            sites = {s[1].store for s in selected}
            tones = {s[1].tone for s in selected}
            pool = ranked
            if len(selected) == 2 and len(tones) == 1:
                # 同一品类优先保留一张不同风格的辅图，避免三个近似白底图。
                pool = [row for row in ranked if row[1].tone not in tones] or ranked
            entry = min(
                pool,
                key=lambda x: x[0] + 0.18 * (x[1].store in sites) + 0.21 * (x[1].tone in tones),
            )
            ranked = [
                item
                for item in ranked
                if item[1].url != entry[1].url and np.abs(item[3] - entry[3]).mean() > 6
            ]
            selected.append(entry)
        if not selected:
            return Study(
                status="empty",
                category=category,
                candidates=count,
                message="展示图缺少可靠的视觉信息，已按底图独立设计。",
            )
        for i, entry in enumerate(selected):
            ImageOps.contain(entry[2], (240, 240), Image.Resampling.LANCZOS).save(
                folder / f"reference-{i}.jpg", "JPEG", quality=84
            )
        return summarize(
            [s[1] for s in selected], category, count, subject, [s[4] for s in selected]
        )


def adapt(plan: DesignPlan):
    study = plan.references
    if not study or study.status != "ready":
        return
    brief = plan.brief
    if brief.auto_style:
        default = {
            "蓝色": Style.COOL,
            "青色": Style.COOL,
            "黑色": Style.COOL,
            "灰色": Style.COOL,
            "暖棕色": Style.WARM,
            "红色": Style.WARM,
            "粉色": Style.WARM,
            "黄色": Style.WARM,
        }.get(plan.profile.color, Style.GARDEN)
        brief.style = {
            "柔和暖调": Style.WARM,
            "自然绿调": Style.GARDEN,
            "清透冷调": Style.COOL,
            "深色高反差": Style.COOL,
        }.get(study.lighting, default)
    if brief.mode == "local":
        plan.background = SCENE_NAMES[brief.style] + " · 本地"
    study.visual += (
        ("结合商品配色，选用" if brief.auto_style else "沿用指定的")
        + SCENE_NAMES[brief.style]
        + "。"
    )
    # 参考图只提供布局和表达方式，不能覆盖本品的购买理由或把整图主色当作卖点。
    study.writing += (
        "卖点图优先使用你提供的短句。"
        if brief.selling_points
        else "场景图写使用时机，卖点图讲选择理由，细节图聚焦实物。"
    )


def art_direction(plan: DesignPlan, prompt: str):
    study = plan.references
    if not study or study.status != "ready":
        return ""
    space = {
        "center": "lower center, keep top third quiet",
        "left": "left, keep top right quiet",
        "right": "right, keep top left quiet",
    }[study.layout]
    light = LIGHTING[study.lighting] if plan.brief.auto_style and not prompt else ""
    # 来源标题、OCR 与网页描述绝不进入模型提示词。
    return " ".join(x for x in (light, "Reserve open display space at the " + space + ".") if x)
