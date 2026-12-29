"""器皿内局部展示。只允许经 SAM 和食品筛选的真实可见弧面，绝不填补缺失区域。"""

import numpy as np
from PIL import Image

from app.application.product.particles import (
    encode_mask,
    extract,
    fingerprint,
    inscribed,
    screen,
    shared_pixels,
    verified_tile,
)
from app.domain.design.art import RimSource
from app.domain.design.models import StudioError


def arc_score(alpha):
    """取上半弧横截面，拒绝直切、空洞、多物相连及窄条轮廓。"""
    h, w = alpha.shape
    depth = round(w * 0.53)
    if w < 114 or depth + 8 > h or h > 1.1 * w:
        return 0
    cols = alpha[:depth]
    widths = cols.sum(axis=1) / w
    left = cols.argmax(axis=1) / w
    right = 1 - cols[:, ::-1].argmax(axis=1) / w
    # 顶端三行允许取样锯齿，不改写或填补任何像素。
    gaps = right - left - widths
    if gaps.max() > 0.055 or (gaps[3:] > 0.025).any() or widths.min() <= 0:
        return 0
    # 限定可见弧顶宽度、肩部宽度及两侧向外展开幅度。
    if widths[: max(2, depth // 10)].mean() > 0.42 or min(widths[-6:]) < 0.79:
        return 0
    q = depth // 8
    if min(left[q] - left[-q], right[-q] - right[q]) < 0.10:
        return 0
    if np.max(np.abs(np.diff(widths[q:]))) > 0.10:
        return 0
    t = np.arange(1, depth + 1) / depth
    error = np.mean(np.abs(widths - np.sqrt(1 - (1 - t) ** 2)))
    return 1 - error if error < 0.115 else 0


def rim_source(original, row):
    if (
        row.status != "detail"
        or not row.circle
        or row.circle[-1] < 50
        or (row.similarity or 0) < 0.24
        or (row.margin or 0) < 0.016
    ):
        return None
    verified_tile(original, row)
    tile = extract(original, row, raw=True)
    if screen(tile, row):
        return None
    alpha = np.asarray(tile.getchannel("A")) > 248
    yy, xx = np.where(alpha)
    alpha = alpha[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    score, turns = max((arc_score(np.rot90(alpha, k)), k) for k in range(4))
    if not score:
        return None
    return RimSource(box=row.box, turns=turns, digest=fingerprint(tile))


def rim_glare(tile, support, turns):
    """弧顶若有横贯中部的低饱和反光带，沿法向内缩掩膜，只做交集。"""
    view = np.rot90(np.array(tile.crop(support)), turns)
    w = view.shape[1]
    strip = view[: round(0.26 * w), round(0.37 * w) : round(0.63 * w)]
    rgb = strip[:, :, :3].astype("f")
    saturation = np.ptp(rgb, axis=2) / (rgb.max(axis=2) + 1)
    profile = np.median(np.where(strip[:, :, 3] > 248, saturation, 0), axis=1)
    band = max(4, round(0.05 * w))
    if np.median(profile[band : 2 * band]) > 0.42 or np.median(profile[-band:]) < 0.58:
        return tile
    step = int(np.argmax(profile[band:] - profile[:-band]))
    if profile[step + band] - profile[step] < 0.26:
        return tile
    inset = step + band
    if inset > w * 0.18:
        return None
    mask = np.rot90(np.array(tile.getchannel("A")), turns)
    # 使用上方连续的真实掩膜，透明边界只能缩小。反光之后的纹理仍在原来的坐标。
    y = np.arange(mask.shape[0], dtype=np.int32)[:, None]
    last_gap = np.maximum.accumulate(np.where(mask > 248, -1, y), axis=0)
    inner = np.where(y - last_gap > inset, mask, 0)
    result = tile.copy()
    result.putalpha(Image.fromarray(np.rot90(inner, -turns)))
    return result


def clean_cap(tile, row):
    """从已分割的上弧内提取，不使用被印刷或反光覆盖的边缘。"""
    if row.iou < 0.9 or row.stability < 0.93:
        return None
    mask = tile.getchannel("A")
    support = mask.getbbox()
    if not support:
        return None
    alpha = np.asarray(mask.crop(support)) > 248
    score, turns = max((arc_score(np.rot90(alpha, k)), k) for k in range(4))
    if score < 0.94:
        return None
    tile = rim_glare(tile, support, turns)
    if tile is None or not (support := tile.getchannel("A").getbbox()):
        return None
    alpha = np.rot90(np.asarray(tile.getchannel("A").crop(support)) > 248, turns)
    if arc_score(alpha) < 0.94:
        return None
    h, w = alpha.shape
    depth = round(w * 0.65)
    if depth >= h:
        return None
    x, y = support[:2]
    if turns == 1:
        x += h - depth
    if turns == 2:
        y += h - depth
    r, b = (x + depth, y + w) if turns % 2 else (x + w, y + depth)
    part = tile.crop((x, y, r, b))
    if screen(part, row):
        return None
    center = inscribed(np.asarray(part.getchannel("A")) > 248)
    if center[-1] < 50:
        return None
    l, t = row.box[:2]
    return row.model_copy(
        update={
            "box": (l + x, t + y, l + r, t + b),
            "mask": encode_mask(part.getchannel("A")),
            "trimmed": True,
            "circle": center,
            "status": "detail",
            "reason": "仅保留通过复筛的实拍弧面",
        }
    )


def recover_arcs(original, rows, classifier, shape, reader):
    """原实例和安全裁片均需通过分类。拒绝复用同一取景或颜色相近的近重复纹理。"""
    from app.application.product.materials import flat

    accepted = [r for r in rows if r.status == "detail"]
    if not accepted or len(accepted) >= 4 or any(r.status == "whole" for r in rows):
        return rows
    candidates, images = [], []
    for i, row in enumerate(rows):
        if row.status != "reject" or row.reason not in (
            "深色印刷或包装边缘",
            "白字或强反光覆盖",
            "可见轮廓不完整",
        ):
            continue
        tile = extract(original, row, raw=True)
        cap = clean_cap(tile, row)
        if not cap:
            continue
        view = flat(extract(original, cap, raw=True))
        if reader and reader(view).strip():
            continue
        images.extend([flat(tile), view])
        candidates.append((i, cap))
    if not candidates:
        return rows
    scores = classifier.particle_scores(images, shape)
    result = list(rows)
    used = []

    def remember(row):
        raw = extract(original, row, raw=True)
        ref = rim_source(original, row)
        thumb = None
        if ref:
            aligned = raw.crop(raw.getchannel("A").getbbox()).rotate(90 * ref.turns, expand=True)
            tip = aligned.crop((0, 0, aligned.width, round(aligned.width * 0.53)))
            thumb = np.asarray(flat(tip).resize((24, 12)), dtype="f")
        region = row.box, raw.getchannel("A")
        if row.trimmed and (
            thumb is None
            or any(
                shared_pixels(region, old)
                or (other is not None and np.mean(np.abs(thumb - other)) < 6)
                for old, other in used
            )
        ):
            return False
        used.append((region, thumb))
        return True

    for row in accepted:
        remember(row)
    for (i, row), original_score, cropped_score in zip(
        candidates, scores[::2], scores[1::2], strict=True
    ):
        if not all(s >= 0.24 and m >= 0.016 for s, m in (original_score, cropped_score)):
            continue
        row.similarity, row.margin = (
            round(float(min(a, b)), 4) for a, b in zip(original_score, cropped_score, strict=True)
        )
        row.rgb_sha256 = fingerprint(extract(original, row))
        if remember(row):
            result[i] = row
            if len(used) == 4:
                break
    return result


def visible_arcs(plan, original, indices):
    from app.application.product.product_source import verify_cutout

    verify_cutout(plan, original)
    proof = plan.source
    limit = 4 if plan.production.edition >= 12 else 2
    if not proof.food or not proof.segmentation or not 1 <= len(indices) <= limit:
        raise StudioError("缺少可核验的食品局部。")
    used = []
    tiles = []
    for i in indices:
        if not 0 < i < len(plan.production.takes):
            raise StudioError("摆盘取景编号无效。")
        take = plan.production.takes[i]
        ref = take.rim
        if (
            not ref
            or take.use != "macro"
            or take.source != "cutout"
            or ref.box not in proof.particles
        ):
            raise StudioError("未核验的局部不能用于器皿展示。")
        x, y, r, b = ref.box
        l, t, u, v = take.box
        if not (l <= x < r <= u and t <= y < b <= v):
            raise StudioError("食品取景与实拍区域不符。")
        rows = [row for row in proof.instances if row.box == ref.box]
        if len(rows) != 1 or rim_source(original, rows[0]) != ref:
            raise StudioError("食品局部轮廓与取样记录不一致。")
        tile = extract(original, rows[0], raw=True)
        alpha = tile.getchannel("A")
        if any(shared_pixels((ref.box, alpha), previous) for previous in used):
            raise StudioError("器皿中的实拍区域重复。")
        tile = tile.crop(tile.getchannel("A").getbbox())
        tiles.append(tile.rotate(90 * ref.turns, expand=True))
        used.append((ref.box, alpha))
    return tiles
