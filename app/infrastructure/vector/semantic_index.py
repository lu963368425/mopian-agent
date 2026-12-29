"""只读取目录快照和独立语义缓存，保留原始视觉索引作回退。"""

import hashlib
import io
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from app.application.retrieval.design_quality import CLUTTER, EDITORIAL
from app.application.retrieval.fine_category import (
    KINDS,
    conflict,
    keyword,
    packaging_family,
    refine,
)
from app.application.retrieval.fusion import consensus
from app.application.retrieval.semantic_search import (
    LABELS,
    Gallery,
    Query,
    rank,
    recognize,
    semantic_prompt,
)
from app.application.retrieval.shape_evidence import CROP_PHRASES, FOCUS, PHRASES, resolve_parts
from app.application.retrieval.snack_search import described_snack, infer_snack
from app.domain.catalog.snacks import GROUPS, SNACK, snack_type
from app.domain.design.models import StudioError
from app.domain.retrieval.visual import Asset, Hit
from app.infrastructure.embedding.clip_model import VERSION, ClipModel, unit
from app.infrastructure.embedding.multichannel_weights import FILES as MULTI_FILES
from app.infrastructure.embedding.visual_encoder import DESIGN, SUBJECT, VISION, rgb, validate
from app.infrastructure.vector.multi_index import MultiIndex
from app.infrastructure.vector.quality_cache import QualityCache
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.reference_vision import read_package

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Snapshot:
    galleries: dict
    stamp: tuple
    rejected: Counter


def fingerprint(paths):
    def entry(path):
        try:
            info = path.stat()
            return (info.st_ino, info.st_size, info.st_mtime_ns)
        except FileNotFoundError:
            return None

    return tuple(entry(p) for p in paths)


def subcategory(asset):
    if asset.category == SNACK:
        return snack_type(asset.title)
    match = keyword(asset.title, (asset.category,))
    return (match.name if match else "", "")


def linked_subjects(assets, subjects, allowed=None):
    """按完整平台、商品及规格键关联。无主图的详情行保留零向量供回退。"""
    if not subjects:
        return None
    vectors = defaultdict(list)
    for i, (asset, vector) in enumerate(zip(subjects.assets, subjects.semantic, strict=True)):
        if allowed is not None and not allowed[i]:
            continue
        if asset.category in (*FOCUS, SNACK) and asset.product_id:
            vectors[asset.category, asset.product_id].append(vector)
    if not vectors:
        return None
    parents = np.zeros((len(assets), subjects.semantic.shape[1]), dtype=np.float32)
    for i, asset in enumerate(assets):
        key = asset.category, asset.product_id
        if key in vectors:
            parents[i] = np.mean(vectors[key], axis=0)
    return parents


def read_cache(path):
    """服务与重建脚本共用版本和完整性校验。"""
    with np.load(path, allow_pickle=False) as source:
        if str(source["version"]) != VERSION:
            raise ValueError("语义索引版本不符")
        matrix = source["vectors"]
        keys = source["keys"].tolist()
        if (
            matrix.dtype != np.float32
            or matrix.shape != (len(keys), 512)
            or len(set(keys)) != len(keys)
            or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
        ):
            raise ValueError("语义索引损坏")
        return dict(zip(keys, matrix, strict=True))


def category_support(category, gallery, eligible, clip, multi):
    """每路至少两个不同商品同意。排除近乎相同的图片，不能用原图给自己背书。"""
    if not category or not multi:
        return ()
    votes = []
    for name, scores in (
        ("CLIP", clip),
        ("SigLIP 2", gallery.multi["sig"] @ multi["sig"]),
        ("DINOv2", gallery.multi["dino"] @ multi["dino"]),
    ):
        items = {}
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] < 0.48:
                break
            if not eligible[i] or scores[i] >= 0.97:
                continue
            item = gallery.assets[i]
            items.setdefault(item.product_id or item.asset_id, item.category)
            if len(items) == 3:
                break
        if list(items.values()).count(category) >= 2:
            votes.append(name)
    return tuple(votes)


class SemanticIndex(SQLiteVectorIndex):
    def __init__(self, data, root, *, multichannel=False, multi_cache=None):
        super().__init__(data)
        self.model_path = root
        self.multi_root = root.parent / "multichannel"
        self.multi_cache = multi_cache or (data / "multichannel-v1.npz")
        self.multichannel = multichannel
        self.multi = None
        self.multi_stamp = None
        self.cache = data / "semantic-v1.npz"
        self.ocr = data / "design-ocr-v1.json"
        self.lock = Lock()
        self.model = None
        self.parts = None
        self.snack_types = None
        self.snapshot = None
        self.failed = None

    def stamp(self):
        paths = [self.path, Path(str(self.path) + "-wal"), self.cache, self.ocr, self.model_path]
        if self.multichannel:
            paths.extend([self.multi_cache, *(self.multi_root / name for name in MULTI_FILES)])
        return fingerprint(paths)

    def _ensure_model(self):
        if self.model is None:
            model = ClipModel(self.model_path)
            self.classes, self.good, self.bad = model.prototypes()
            self.art = model.texts(EDITORIAL)
            self.clutter = model.texts(CLUTTER)
            self.types = model.texts(["a product photo of " + k.phrase for k in KINDS])
            self.parts = model.texts(PHRASES)
            self.crops = model.texts(CROP_PHRASES)
            self.model = model

    def online_model(self):
        # 空库第一次检索也需要编码器，不能依赖已存在的批量索引。
        with self.lock:
            self._ensure_model()
            return self.model

    def encode_preview(self, jpeg):
        if self.model is None:
            return {}
        with Image.open(io.BytesIO(jpeg)) as image:
            return {VERSION: self.model.images([image])[0]}

    @staticmethod
    def write_asset(db, asset, vectors, jpeg):
        # 传统向量和增量 CLIP 向量同一事务发布，不改写批量 npz 文件。
        classic = dict(vectors)
        semantic = classic.pop(VERSION, None)
        SQLiteVectorIndex.write_asset(db, asset, classic, jpeg)
        if semantic is not None:
            db.execute(
                "INSERT INTO embeddings VALUES(?,?,?,?)",
                (asset.space, asset.asset_id, VERSION, unit(semantic).astype("<f4").tobytes()),
            )

    def _load(self, stamp):
        cache = read_cache(self.cache) if self.cache.is_file() else {}
        self._ensure_model()
        try:
            ocr = json.loads(self.ocr.read_text()) if self.ocr.is_file() else {}
            if not isinstance(ocr, dict):
                raise TypeError
            ocr = {
                k: v
                for k, v in ocr.items()
                if isinstance(v, list) and len(v) == 3 and all(isinstance(x, int) for x in v)
            }
        except (ValueError, TypeError, OSError):
            logger.warning("设计图文字统计不可用，本轮仅使用画面筛选")
            ocr = {}
        parts = {"subject": [], "design": []}
        rejected = Counter()
        pictures, keys = {}, {}
        scores = QualityCache()
        with self.connect() as db:
            vectors = {}
            incremental = {}
            for sp, i, enc, b in db.execute(
                "SELECT space,id,encoder,vector FROM embeddings ORDER BY id"
            ):
                if enc == VERSION:
                    if len(b) == 512 * 4:
                        vec = np.frombuffer(b, dtype="<f4")
                        if np.isclose(np.linalg.norm(vec), 1, atol=1e-4):
                            incremental[sp, i] = vec
                    continue
                if enc not in (VISION, SUBJECT, DESIGN):
                    continue
                try:
                    vector = np.frombuffer(b, dtype="<f4")
                    validate(enc, vector)
                except (ValueError, StudioError):
                    continue
                vectors.setdefault((sp, i), {})[enc] = vector
            for sp, i, p, c, t, jpeg in db.execute(
                "SELECT space,id,product_id,category,title,jpeg FROM media WHERE demo=0 ORDER BY id"
            ):
                if not c or c == "未确认":
                    continue
                if conflict(c, t):
                    if sp == "design":
                        rejected["title_conflict"] += 1
                    continue
                digest = hashlib.sha256(jpeg).hexdigest()
                visual = vectors.get((sp, i), {})
                if (SUBJECT if sp == "subject" else DESIGN) not in visual:
                    continue
                vec = incremental.get((sp, i), cache.get(digest))
                if vec is None:
                    # 新增量仅在当前快照计算，批量入库后可用脚本持久化。
                    with Image.open(io.BytesIO(jpeg)) as img:
                        vec = self.model.images([img])[0]
                quality = 0.0
                if sp == "design":
                    margin = float(max(self.bad @ vec) - max(self.good @ vec))
                    reading = ocr.get(digest, (0, 0, 0))
                    style = float(max(self.art @ vec) - max(self.clutter @ vec))
                    reason, quality = scores.score(jpeg, digest, reading, margin, style)
                    if reason:
                        rejected[reason] += 1
                        continue
                if self.multichannel and stamp[5]:
                    pictures[digest] = jpeg
                    keys[sp, i] = digest
                parts[sp].append((Asset(sp, i, p, c, t), vec, visual, quality))
        scores.publish()
        galleries = {}
        for sp in ("subject", "design"):
            rows = parts[sp]
            if not rows:
                continue
            assets, vecs, legacy, qualities = zip(*rows, strict=True)
            mat = np.stack(vecs)
            labels = np.array(
                [LABELS.index(a.category) if a.category in LABELS else -1 for a in assets]
            )
            common = set.intersection(*(set(d) for d in legacy))
            classic = {enc: np.stack([row[enc] for row in legacy]) for enc in common}
            sims = mat @ self.classes.T
            kinds, forms = zip(*(subcategory(a) for a in assets), strict=True)
            galleries[sp] = Gallery(
                list(assets),
                mat,
                labels,
                classic,
                sims - sims.mean(axis=1, keepdims=True),
                np.array(qualities),
                np.array(kinds),
                np.array(forms),
                linked_subjects(assets, galleries.get("subject")) if sp == "design" else None,
            )
        if self.snack_types is None and any(
            np.any(g.labels == LABELS.index(SNACK)) for g in galleries.values()
        ):
            self.snack_types = self.model.texts(
                ["a product photo of " + phrase for phrase, _ in GROUPS.values()]
            )
        if self.multichannel:
            try:
                if not all(stamp[5:]):
                    raise FileNotFoundError
                if self.multi is None or self.multi_stamp != stamp[6:]:
                    self.multi = MultiIndex(self.multi_root)
                    self.multi_stamp = stamp[6:]
                galleries = self.multi.bind(galleries, self.multi_cache, pictures, keys)
            except Exception as exc:  # noqa: BLE001 - ONNX 失败时保留 CLIP 快照
                self.multi = None
                logger.warning("多路权重或索引不可用，回退 CLIP %s", type(exc).__name__)
        return Snapshot(galleries, stamp, rejected)

    def current(self):
        with self.lock:
            stamp = self.stamp()
            if stamp[0] is None or stamp == self.failed:
                return None
            if self.snapshot is None or self.snapshot.stamp != stamp:
                try:
                    if stamp[2] is None:
                        with self.connect() as db:
                            if not db.execute(
                                "SELECT 1 FROM embeddings WHERE encoder=? LIMIT 1", (VERSION,)
                            ).fetchone():
                                return None
                    self.snapshot = self._load(stamp)
                except Exception as exc:  # noqa: BLE001 - 损坏的模型和索引不能阻塞旧库
                    self.failed = stamp
                    logger.warning("本地语义索引不可用，回退视觉索引 %s", type(exc).__name__)
                    return None
            return self.snapshot

    def prepare_query(self, photo, subject, explicit, prior, text, eligible=None):
        snapshot = self.current()
        if not snapshot:
            return None
        flat = ImageOps.expand(rgb(subject), border=max(subject.size) // 10, fill="white")
        group = snapshot.galleries.get("subject")
        category = explicit
        multi = None
        paddle = ""
        encoder = self.multi
        if encoder and group and group.multi is not None:
            # 只并行独立的本地推理。远端调用、预算和任务断点仍由主线程串行管理。
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-features") as pool:
                future = pool.submit(
                    copy_context().run, encoder.query, photo.copy(), flat.copy(), text
                )
                full, crop = self.model.images([photo, flat])
                try:
                    multi, paddle = future.result()
                except Exception as exc:  # noqa: BLE001 - 单次推理失败仍可使用 CLIP
                    logger.warning("本轮多路编码失败，使用 CLIP %s", type(exc).__name__)
        else:
            full, crop = self.model.images([photo, flat])
        visual = unit(0.45 * full + 0.55 * crop)
        kind = basis = form = ""
        if group:
            sim = group.semantic @ visual
            labels = group.labels
            kinds = group.kinds
            mask = np.ones(len(sim), dtype=bool)
            if eligible:
                mask = np.array([eligible(a.asset_id) for a in group.assets], dtype=bool)
                # Held-out and near-duplicate primary images must not leak back
                # into design ranking through a different image of that listing.
                design = snapshot.galleries.get("design")
                if design and design.parents is not None and not mask.all():
                    design = replace(design, parents=linked_subjects(design.assets, group, mask))
                    snapshot = replace(snapshot, galleries={**snapshot.galleries, "design": design})
            if multi and eligible:
                # Exclude held-out assets from every rank denominator and every category vote.
                banks = {}
                for space, g in snapshot.galleries.items():
                    allowed = (
                        mask.copy()
                        if space == "subject"
                        else np.array([eligible(a.asset_id) for a in g.assets], dtype=bool)
                    )
                    banks[space] = replace(g, multi={**g.multi, "eligible": allowed})
                snapshot = replace(snapshot, galleries=banks)
            # 新类没有固定原型。仅在近邻证据充分时复用，绝不让 -1 参与固定类投票。
            if not category and np.any(mask & (labels < 0)):
                best = int(np.argmax(np.where(mask, sim, -np.inf)))
                if labels[best] < 0 and sim[best] >= 0.65:
                    winner = group.assets[best].category
                    other = mask & np.array([a.category != winner for a in group.assets])
                    if sim[best] - sim[other].max(initial=-1) >= 0.045:
                        category = winner
            if category and category not in LABELS:
                return Query(
                    visual, category, bool(explicit), None, snapshot, basis="开放品类", multi=multi
                )
            mask &= labels >= 0
            full_sim = sim
            sim, labels = sim[mask], labels[mask]
            kinds = kinds[mask]
            if not category:
                category = recognize(sim, labels, self.classes @ visual, prior)
            snacks = labels == LABELS.index(SNACK)
            possible_snack = not category and np.any(snacks & (sim >= 0.54))
            needs_ocr = (
                not described_snack(text).kind
                if category == SNACK
                else (possible_snack or packaging_family(category, sim, labels))
                and not keyword(text)
            )
            reading = (
                read_package(self.model_path.parent.parent / "vision", rgb(photo))
                if needs_ocr
                or (
                    not explicit
                    and category in ("", *FOCUS, "充电宝", "充电器", "鼠标", "水瓶", "随行杯")
                )
                else ""
            )
            if paddle:
                reading = (reading + " " + paddle).strip()
            if self.parts is not None and not explicit and len(sim):
                winner = resolve_parts(
                    category,
                    explicit,
                    reading,
                    sim,
                    labels,
                    self.classes @ visual,
                    self.parts @ visual,
                    self.parts @ group.semantic[mask].mean(axis=0),
                    subject,
                    self.crops @ crop,
                )
                if winner:
                    category = winner
                    basis = "局部结构与用途证据"
            if multi:
                selected = consensus(
                    category,
                    explicit,
                    basis,
                    group.labels,
                    mask,
                    full_sim,
                    group.multi["sig"] @ multi["sig"],
                    group.multi["dino"] @ multi["dino"],
                    encoder.classes @ multi["sig"],
                    reading,
                )
                if selected != category:
                    category, kind, form, basis = selected, "", "", "多路视觉与语义共识"
            if (
                possible_snack
                and not category
                and snack_type(reading).form
                and not keyword(reading)
            ):
                category = SNACK
            if category == SNACK:
                background = None
                if self.snack_types is not None and snacks.sum() >= 30:
                    # 与近邻投票使用相同的留出范围。
                    indices = np.flatnonzero(mask)[snacks]
                    background = self.snack_types @ group.semantic[indices].mean(axis=0)
                hint, basis = infer_snack(
                    text,
                    reading,
                    self.snack_types @ visual if self.snack_types is not None else (),
                    sim[snacks],
                    kinds[snacks],
                    background,
                )
                kind, form = hint
            else:
                category, kind, refined = refine(
                    category,
                    explicit,
                    text,
                    reading,
                    sim,
                    labels,
                    self.types @ visual,
                    subject.height / subject.width,
                )
                basis = refined or basis
        elif category == SNACK:
            kind, form = described_snack(text)
            if kind:
                basis = "用户描述"
        phrase = semantic_prompt(text, category)
        intent = self.model.texts([phrase])[0] if phrase else None
        votes = category_support(category, group, mask, full_sim, multi) if group else ()
        return Query(
            visual, category, bool(explicit), intent, snapshot, kind, basis, form, multi, votes
        )

    def search(
        self, space, vectors, category, limit, minimum, *, same_category=False, context=None
    ):
        if context is None:
            return super().search(
                space, vectors, category, limit, minimum, same_category=same_category
            )
        snapshot = context.backend
        group = snapshot.galleries.get(space)
        if self.stamp() != snapshot.stamp:
            raise StudioError("图库已变化，请重新查询。")
        if not group:
            if space == "design" and snapshot.rejected:
                return []
            return super().search(
                space, vectors, category, limit, minimum, same_category=same_category
            )
        main = space == "subject"
        key = (
            DESIGN
            if not main
            else VISION
            if VISION in group.classic and VISION in vectors
            else SUBJECT
        )
        validate(key, vectors[key])
        visual = group.classic[key] @ vectors[key]
        fused = context.multi is not None and group.multi is not None
        try:
            order, scores, cosines = rank(
                group, context, visual, design=not main, strict=same_category
            )
        except (KeyError, IndexError, TypeError, ValueError, FloatingPointError) as exc:
            if not fused:
                raise
            logger.warning("多路查询与当前快照不兼容，回退 CLIP %s", type(exc).__name__)
            fused = False
            order, scores, cosines = rank(
                group, replace(context, multi=None), visual, design=not main, strict=same_category
            )
        selected = []
        seen = set()
        with self.connect() as db:
            for j in order:
                if len(selected) >= limit:
                    break
                a = group.assets[j]
                if a.product_id in seen:
                    continue
                row = db.execute(
                    "SELECT jpeg FROM media WHERE space=? AND id=? AND demo=0 AND product_id=?",
                    (space, a.asset_id, a.product_id),
                ).fetchone()
                if row:
                    selected.append(
                        Hit(
                            a,
                            float(scores[j]),
                            row[0],
                            VERSION + ("+siglip2+dinov2+ppocrv5+rrf+" if fused else "+") + key,
                            float(cosines[j]),
                            float(group.quality[j]) if not main else None,
                        )
                    )
                    seen.add(a.product_id)
        if self.stamp() != snapshot.stamp:
            raise StudioError("图库已变化，请重新查询。")
        return selected
