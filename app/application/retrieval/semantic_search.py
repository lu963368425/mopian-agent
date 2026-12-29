"""双库融合排序。检索条件来自本轮图片与用户描述，分类标签仅用于软排序。"""

import re
from dataclasses import dataclass

import numpy as np

from app.application.retrieval.fusion import rerank
from app.application.retrieval.snack_search import snack_scores
from app.domain.catalog.discovery import QUERIES
from app.domain.catalog.snacks import SNACK
from app.domain.retrieval.visual import Asset

LABELS = tuple(QUERIES)
# 英文短语与本地中英文意图配对，不直接把长对话交给 CLIP。
DETAILS = (
    (r"户外|露营|outdoor", "outdoors in nature"),
    (r"桌面|办公|desk", "on an office desk"),
    (r"特写|局部|细节|close.up", "a detailed closeup"),
    (r"模特|佩戴|上身|穿搭", "a person wearing or using it"),
    (r"极简|纯白|minimal", "a minimalist studio shot"),
    (r"电竞|霓虹|RGB", "colorful RGB lighting"),
    (r"自然光|植物|光影", "sunlight and plants"),
    (r"暖调|暖光", "soft warm lighting"),
    (r"冷调|清透", "a cool blue background"),
)


def semantic_prompt(text, category):
    tags = [tag for expr, tag in DETAILS if re.search(expr, text, re.IGNORECASE)]
    if not tags:
        return ""
    return "a product photo of " + QUERIES.get(category, "an item") + ", " + ", ".join(tags[:3])


@dataclass(frozen=True)
class Gallery:
    assets: list[Asset]
    semantic: np.ndarray
    labels: np.ndarray
    classic: dict[str, np.ndarray]
    visual_text: np.ndarray
    quality: np.ndarray
    kinds: np.ndarray | None = None
    forms: np.ndarray | None = None
    parents: np.ndarray | None = None
    multi: dict | None = None


@dataclass(frozen=True)
class Query:
    visual: np.ndarray
    category: str
    explicit: bool
    intent: np.ndarray | None
    backend: object
    kind: str = ""
    basis: str = ""
    form: str = ""
    multi: dict | None = None
    support: tuple[str, ...] = ()


def recognize(similarities, labels, text_scores, prior):
    """CLIP 图文匹配 + 最近邻投票。无充分证据时返回空，允许跨类查找。"""
    order = np.argsort(-similarities, kind="stable")[:9]
    if not len(order) or similarities[order[0]] < 0.47 or text_scores.max() < 0.22:
        return ""
    # 取相对支持度，弱化大量近乎并列的商品。
    weights = np.exp((similarities[order] - similarities[order[0]]) / 0.045)
    votes = np.bincount(labels[order], weights=weights, minlength=len(LABELS))
    probs = np.exp((text_scores - text_scores.max()) / 0.022)
    evidence = 0.58 * votes / votes.sum() + 0.42 * probs / probs.sum()
    if prior in LABELS:
        evidence[LABELS.index(prior)] += 0.05
    best, second = np.argsort(-evidence)[:2]
    if evidence[best] < 0.32 or evidence[best] - evidence[second] < 0.06:
        return ""
    return LABELS[best]


def rank(gallery, query, classic, *, design, strict):
    """以独立的通道做候选召回。融合分只用于同一库内部排序。"""
    semantic = gallery.semantic @ query.visual
    known = query.category in LABELS
    cat = LABELS.index(query.category) if known else -1
    same = (gallery.labels == cat) if known else np.zeros(len(semantic), dtype=bool)
    if query.category and not known:
        same = np.array([a.category == query.category for a in gallery.assets])
    valid = np.ones(len(same), dtype=bool)
    if query.category and (strict or not known or (query.explicit and not design)):
        valid &= same
    intent = gallery.semantic @ query.intent if query.intent is not None else None
    specific = np.zeros(len(same), dtype=bool)
    if query.kind and gallery.kinds is not None:
        specific = same & (gallery.kinds == query.kind)
    if query.category == SNACK:
        valid, scores = snack_scores(
            gallery, query, semantic, classic, same, specific, intent, design
        )
    elif design:
        # 既看实际画面是否像目标品类，也看来源商品。避免只按来源给优惠券加分。
        affinity = gallery.visual_text[:, cat] if known else np.zeros_like(semantic)
        valid &= (
            (semantic >= 0.44)
            | ((semantic >= 0.38) & same & (gallery.labels < 0) & (gallery.quality >= 0.4))
            | ((semantic >= 0.36) & same & (affinity > 0.035))
            | (
                same
                & (semantic >= 0.32)
                & (specific | (affinity > 0.025))
                & (gallery.quality >= 0.46)
            )
        )
        # 画面与目标类的关联低于跨类均值且构图评分偏低，不因来源标签相同而补位。
        if known:
            valid &= (affinity >= 0) | (gallery.quality >= 0.5)
        confidence = np.clip(affinity / 0.1, 0, 1)
        scores = (
            0.34 * semantic
            + 0.06 * classic
            + 0.12 * confidence
            + 0.19 * same
            + 0.29 * gallery.quality
            + 0.065 * specific
        )
        if intent is not None:
            scores = (scores + 0.22 * np.clip((intent - 0.18) / 0.15, 0, 1)) / 1.22
    else:
        valid &= (
            (semantic >= 0.56)
            | ((classic >= 0.55) & (semantic >= 0.45))
            | ((same & (semantic >= 0.44)) | (specific & (semantic >= 0.38)))
        )
        scores = 0.61 * semantic + 0.28 * classic + 0.11 * same
        if query.kind:
            scores = 0.51 * semantic + 0.23 * classic + 0.17 * same + 0.09 * specific
        if intent is not None:
            scores = (scores + 0.035 * np.clip((intent - 0.18) / 0.15, 0, 1)) / 1.035
    if (
        known
        and intent is None
        and query.category in {"彩妆", "音箱", "游戏耳机", "入耳式耳机", "头戴式耳机"}
    ):
        # Match a detail panel using its listing's primary image as secondary evidence.
        # Never re-admit rejected quality candidates or hard filter across all design styles.
        parent = semantic
        if design and gallery.parents is not None:
            parent = np.where(gallery.parents.any(axis=1), gallery.parents @ query.visual, semantic)
        aligned = same & (parent >= 0.47)
        scores = (scores + 0.13 * aligned + 0.05 * same * np.maximum(0, parent)) / 1.18
    # 分数只用于展示和排序，保留原始余弦值供核验。
    order = np.argsort(-scores, kind="stable")
    order = order[valid[order]]
    if query.multi is not None and gallery.multi is not None:
        order, scores = rerank(gallery, query, order, scores, semantic, same, valid, design, strict)
    return order, np.clip(scores, 0, 1), semantic
