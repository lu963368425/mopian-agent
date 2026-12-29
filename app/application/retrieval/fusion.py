"""Local retrieval policy. Only rank positions cross embedding spaces."""

import hashlib
import re

import numpy as np

from app.application.retrieval.fine_category import DRINK, LABELS, keyword
from app.domain.catalog.snacks import SNACK


def terms(value):
    # Only hashed title/packaging tokens leave the OCR step. No free OCR text in checkpoints.
    parts = re.findall(r"[a-z][a-z0-9]{2,}|[\u3400-\u9fff]{2,}", value.casefold())
    words = set()
    for part in parts:
        if part.isascii():
            words.add(part)
        else:
            words.update(part[i : i + 2] for i in range(len(part) - 1))
    return frozenset(hashlib.sha256(t.encode()).hexdigest()[:16] for t in words)


def ordered(values, mask, depth=80):
    rows = np.flatnonzero(mask)
    return rows[np.argsort(-values[rows], kind="stable")[:depth]]


def rrf(size, routes, k=30):
    """Weighted reciprocal rank fusion. Each route supplies distinct IDs in descending order."""
    out = np.zeros(size, dtype=np.float64)
    for weight, order in routes:
        if len(order):
            out[order] += weight / (k + 1 + np.arange(len(order)))
    return out


def consensus(base, explicit, basis, labels, mask, clip, sig, dino, classes, reading):
    """Independent queries vote only on eligible catalog items. Abstain on weak evidence."""
    if (
        explicit
        or (base and base not in LABELS)
        or basis in ("用户描述", "包装用途词", "包装护肤词", "包装品名", "局部结构与用途证据")
    ):
        return base
    if not mask.any():
        return base
    routes = [ordered(x, mask, 9) for x in (clip, sig, dino)]
    if sig[routes[1][0]] < 0.38 or clip[routes[0][0]] < 0.38:
        return base
    votes = []
    for route in routes:
        weights = 1 / (1 + np.arange(len(route)))
        votes.append(
            np.bincount(labels[route], weights=weights, minlength=len(LABELS)) / weights.sum()
        )
    semantic = np.exp((classes - classes.max()) / 0.015)
    score = 0.17 * votes[0] + 0.34 * votes[1] + 0.24 * votes[2] + 0.25 * semantic / semantic.sum()
    cue = keyword(reading)
    if cue and cue.category in LABELS:
        i = LABELS.index(cue.category)
        if score[i] > 0.1:
            score[i] += 0.22
    first, second = np.argsort(-score, kind="stable")[:2]
    winner = LABELS[first]
    if winner == base:
        return base
    if base in DRINK and winner in DRINK:
        # Shared cylindrical silhouette. Require independent semantic evidence or a package label.
        if classes[first] <= classes[LABELS.index(base)] and not (cue and cue.category == winner):
            return base
        threshold, margin = 0.40, 0.07
    else:
        threshold, margin = (0.54, 0.18) if base else (0.42, 0.14)
    if (
        score[first] >= threshold
        and score[first] - score[second] >= margin
        and sum(int(np.argmax(v) == first) for v in votes) >= 2
    ):
        return winner
    return base


def rerank(gallery, query, clip_order, clip_scores, cosines, same, valid, design, strict):
    """Union of independently gated candidates. Keep score and raw CLIP cosine separate."""
    bank, q = gallery.multi, query.multi
    sig = bank["sig"] @ q["sig"]
    dino = bank["dino"] @ q["dino"]
    eligible = bank["eligible"]
    # Preserve existing snack subtype, relevance and negative rules. For other categories,
    # a strong same-category pair can rescue a candidate below the legacy CLIP cut.
    if query.category and query.category != SNACK:
        extra = same & (sig >= 0.42) & (dino >= 0.34) & (cosines >= 0.28)
        if design:
            extra &= gallery.quality >= 0.46
        valid = valid | extra
    valid = valid & eligible
    if query.category and (strict or query.explicit or query.category not in LABELS):
        valid &= same
    if not valid.any():
        return np.array([], dtype=int), clip_scores
    original = clip_order[valid[clip_order]]
    depth = max(80, min(len(original), 160))
    routes = [
        (1.6 if design else 1.0, original[:depth]),
        (1.0, ordered(sig, valid, depth)),
        (0.55 if design else 0.85, ordered(dino, valid, depth)),
    ]
    if design:
        routes.append((0.6, ordered(gallery.quality, valid, depth)))
        if q["intent"] is not None:
            routes.append((0.75, ordered(bank["sig"] @ q["intent"], valid, depth)))
    if q["tokens"]:
        tokens = set(q["tokens"])
        lexical = np.array([len(tokens & title) for title in bank["terms"]])
        if np.any(valid & (lexical > 0)):
            routes.append((0.35, ordered(lexical + 0.1 * sig, valid & (lexical > 0), depth)))
    if query.kind and gallery.kinds is not None:
        detail = valid & (gallery.kinds == query.kind)
        if query.form and gallery.forms is not None:
            detail_score = clip_scores + 0.25 * (gallery.forms == query.form)
        else:
            detail_score = clip_scores
        routes.append((0.75, ordered(detail_score, detail, depth)))
    fused = rrf(len(sig), routes)
    # For an inferred label, keep cross-category options, but favour same-category references.
    if query.category:
        fused[~same] *= 0.62
    order = ordered(fused, fused > 0, len(sig))
    # Normalise by the theoretical best reciprocal rank across the active channels.
    return order, np.clip(fused * 31 / sum(w for w, ids in routes if len(ids)), 0, 1)
