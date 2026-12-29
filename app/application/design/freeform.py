"""在缩小的实物蒙版上搜索图文留空区，最终仍按原分辨率复核每个透明像素。"""

from math import ceil

import numpy as np
from PIL import Image, ImageFilter

from app.domain.design.art import Composition
from app.domain.design.models import Kind


def integral(mask):
    return np.pad(mask, ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def clearances(ii, w, h):
    """返回所有能放下所需矩形的左上角，单位为画幅的百分之一。"""
    if w > 92 or h > 92:
        return np.array([]), np.array([])
    occupied = ii[h:, w:] + ii[:-h, :-w] - ii[h:, :-w] - ii[:-h, w:]
    y, x = np.nonzero(occupied[4:-4, 4:-4] == 0)
    return x + 4, y + 4


def mark(mask, rect, bleed):
    x, y, r, b = rect
    mask[max(0, y - bleed) : b + bleed, max(0, x - bleed) : r + bleed] = 1


def inserts(mask, ids, takes, origin, stagger):
    boxes = []
    for order, idx in enumerate(ids):
        take = takes[idx]
        a, b, r, d = take.box
        ratio = (r - a) / (d - b)
        view = take.use == "view"
        # 视角图禁止中心裁剪。给整幅实拍和标签预留空间。
        aspect = min(1.65, max(0.61, ratio)) if view else 1.44 if take.use == "print" else 1
        limit = 44 if len(ids) == 1 else 29
        if not view:
            limit = min(limit, int(min(d - b, (r - a) / aspect) * 2.8 / 16))
        summed = integral(mask)
        for height in range(limit, 17, -2):
            width = round(height * aspect)
            x, y = clearances(summed, width, height)
            safe = (x >= 6) & (x + width <= 94) & (y >= 6) & (y + height <= 94)
            if not safe.any():
                continue
            cx, cy = x + width / 2, y + height / 2
            tx, ty = origin
            if stagger:
                tx += (-1 if order % 2 == 0 else 1) * 8
            ty += (order - (len(ids) - 1) / 2) * 30
            score = np.where(safe, (cx - tx) ** 2 + 1.5 * (cy - ty) ** 2, np.inf)
            i = score.argmin()
            u, v = int(x[i]), int(y[i])
            box = (u, v, u + width, v + height)
            boxes.append(box)
            mark(mask, box, 5)
            break
        else:
            return []
    return boxes


def assets(plan, k, index):
    p = plan.production
    if k == Kind.SCENE or k in p.omit_props or not p.props:
        return []
    used = {i for role, check in plan.checks.items() if role != k for i in check.take_ids}
    views = sorted(
        (i for i, t in enumerate(p.takes) if t.use == "view"),
        key=lambda i: (
            p.takes[i].source == ("side" if k == Kind.FEATURE else "back"),
            i not in used,
        ),
        reverse=True,
    )
    macros = sorted(
        (i for i, t in enumerate(p.takes) if t.use == "macro"),
        key=lambda i: (p.takes[i].source == "detail", i not in used, p.takes[i].quality),
        reverse=True,
    )
    if k == Kind.FEATURE:
        if p.edition >= 13 and any(s.kind == Kind.DETAIL and s.text for s in plan.shots):
            # 优先把唯一的实拍特写留给细节图。用户提供的侧面、印刷内容仍可独立展示。
            macros = (
                [i for i in macros if i not in used] if Kind.DETAIL in plan.checks else macros[1:]
            )
        prints = [i for i, t in enumerate(p.takes) if t.use == "print"]
        return (views or prints or (macros if index == 0 else []))[:1]
    if len(views) > 1 and index == 1:
        return views[:2]
    if views and views[0] in used and macros and index == 0:
        return macros[:2]
    return (views[:1] + macros)[:2]


def solve_free(plan, shot, frame, index, subject):
    p, k = plan.production, shot.kind
    if (
        not shot.text
        or k == Kind.WHITE
        or not p.takes
        or p.unified
        or p.mood == "quiet"
        or index == 2
    ):
        return None
    feature, detail = k == Kind.FEATURE, k == Kind.DETAIL
    if (
        not detail
        and p.props
        and plan.creative.story.prop in ("plate", "boat")
        and any(t.use == "whole" for t in p.takes)
    ):
        return None
    ids = assets(plan, k, index)
    if detail and not ids:
        return None
    ratio = subject.width / subject.height
    if ratio < 0.12 or ratio > 6:
        return None
    anchor = p.locked_anchor or frame.anchor
    if not p.locked_anchor:
        if ratio > 1.20 or (frame.flow == "band" and index == 0):
            anchor = "center"
        elif index and (k != Kind.SCENE or p.background != "photo"):
            anchor = "right" if anchor == "left" else "left"
    sign = 1 if anchor == "left" else -1
    angle = (
        sign * (7 if index == 0 else -4)
        if feature and not p.locked_anchor and anchor != "center"
        else 0
    )
    if plan.creative.source == "vision" and index == 0 and frame.flow == "column":
        angle = 0
    if (
        p.edition >= 13
        and ratio > 1.2
        and feature
        and not p.locked_anchor
        and index == 1
        and not plan.campaign
    ):
        # 宽幅实物不再被三次放在同一水平线上。重新计算旋转后的真实占位。
        angle = -8
    if (
        p.edition >= 13
        and detail
        and not p.locked_anchor
        and plan.creative.source == "local"
        and not plan.campaign
        and p.mood == "auto"
        and plan.brief.auto_style
        and index == 0
        and plan.creative.story.family in ("digital", "general")
    ):
        # 调整拍摄方向后重新求可用留白，避免实拍局部和主标题始终沿同一侧排布。
        angle = -9 if anchor == "left" else 9
    alpha = subject.getchannel("A")
    alpha.thumbnail((400, 400))
    if angle:
        alpha = alpha.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        alpha = alpha.crop(alpha.getbbox())
    aspect = alpha.width / alpha.height
    n = len(shot.text.headline)
    candidates = []
    min_span = 78 if 0.24 < ratio < 0.84 and anchor != "center" else 69
    if p.repairs.get(k) == "sparse":
        min_span = max(min_span, 82)
    # 不预划分文案列，试探标题能否伸入商品轮廓留出的上方或侧面空间。
    for span in (91, 87, 83, 78, 72, 66):
        if span < min_span:
            continue
        w, h = round(span * min(1, aspect)), round(span * min(1, 1 / aspect))
        if min(w, h) < 10:
            continue
        tile = np.array(alpha.resize((w, h), Image.Resampling.BILINEAR)) > 4
        for inset in (4, 10, 16) if anchor != "center" else (4,):
            left = (100 - w) // 2 if anchor == "center" else inset if sign > 0 else 100 - w - inset
            if left < 4 or left + w > 96:
                continue
            floor = (94 if index == 0 else 90) if k == Kind.SCENE else 95
            top = floor - h
            if top < 4:
                continue
            mask = Image.new("L", (100, 100))
            mask.paste(Image.fromarray(tile.astype("uint8")), (left, top))
            occupancy = np.array(mask.filter(ImageFilter.MaxFilter(7)), dtype="i")
            summed = integral(occupancy)
            cx = left + w / 2
            tx = 50 if anchor == "center" else (left + w + 100) / 2 if sign > 0 else left / 2
            ty = 19 if ids else (35 if not index else 25)
            if detail:
                ty = 14
            ty += (frame.lift or 0) * 0.5
            for lines in [1, 2] if n >= 4 else [1]:
                for size in range(13, 3, -1):
                    tw = max(24, ceil(n / lines) * size + 1)
                    th = ceil(size * lines * 1.15)
                    caph = 6 if shot.text.subtitle else 0
                    gap = 4 if caph else 0
                    if caph and p.edition >= 13 and not plan.campaign:
                        if len(shot.text.subtitle) * 2.6 > tw:
                            caph = 7
                        gap = 3
                        if p.repairs.get(k) == "weak_type" and tw < 34:
                            continue
                    height = th + caph + gap
                    x, y = clearances(summed, tw, height)
                    allowed = y + height <= (64 if ids else 73)
                    if not allowed.any():
                        continue
                    px, py = x + tw / 2, y + th / 2
                    loss = np.where(allowed, abs(px - tx) * 0.78 + abs(py - ty), np.inf)
                    loc = loss.argmin()
                    a, b = int(x[loc]), int(y[loc])
                    title = (a, b, a + tw, b + th)
                    cap = (a, b + th + gap, a + tw, b + height)
                    score = (
                        span * 0.67
                        + size * 3.45
                        - loss[loc] * 0.32
                        - abs(cx - 50) * 0.12
                        - (0.88 * (inset - 4) if ids else 0)
                        - abs(span - (frame.scale or 88)) * 0.22
                        - (22 if detail and lines > 1 else 0)
                    )
                    candidates.append(
                        (score, (left, top, left + w, floor), title, cap, lines, occupancy, tx)
                    )
                    break
    best = None
    for score, product, title, cap, lines, occupancy, tx in sorted(candidates, key=lambda v: -v[0])[
        :20
    ]:
        occupied = np.asarray(
            Image.fromarray(occupancy.astype("uint8")).filter(ImageFilter.MaxFilter(5))
        ).copy()
        mark(occupied, (title[0], title[1], title[2], cap[3]), 5)
        boxes = inserts(occupied, ids, p.takes, (tx, (cap[3] + 95) / 2), index == 0)
        if len(boxes) != len(ids):
            continue
        area = sum((r - x) * (b - y) for x, y, r, b in boxes)
        value = score + area * (0.026 if detail and p.edition >= 13 else 0.010)
        if not best or value > best[0]:
            best = value, product, title, cap, lines, boxes
    if not best:
        return None
    _, product, title, cap, lines, boxes = best
    frame.anchor = anchor
    if detail:
        frame.focus = "detail"
    if feature:
        frame.typeface = "bold"
    palette = frame.stage.palette if frame.stage else "oat"
    if k == Kind.SCENE and p.shoot:
        palette = p.shoot.palette
    elif plan.creative.story.family == "snack" and plan.creative.source != "vision":
        palette = (
            ("citrus" if feature else "jade") if not index else ("amber" if feature else "oat")
        )
    flow = (
        "band"
        if anchor == "center"
        else "diagonal"
        if angle
        else "orbit"
        if len(ids) > 1
        else "column"
    )

    def full(rect):
        return tuple(i * 16 for i in rect)

    return Composition(
        free=True,
        layout="daylight"
        if k == Kind.SCENE
        else "broadside"
        if feature
        else "herbarium"
        if palette == "jade"
        else "editorial",
        palette=palette,
        product=full(product),
        heading=full(title),
        caption=full(cap),
        windows=[full(b) for b in boxes],
        indices=ids,
        angle=angle,
        lines=lines,
        flow=flow,
    )
