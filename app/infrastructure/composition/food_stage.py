"""以真实掩膜求前后遮挡关系。切口只能在容器内部或完全被前景盖住。"""

import numpy as np
from PIL import Image, ImageOps

from app.infrastructure.composition.rim import lip, prop
from app.infrastructure.lighting.table_light import (
    field,
    finish_vessel,
    ground_vessel,
    illuminate_food,
    verify_exposure,
)
from app.infrastructure.rendering.layout import UnsafeLayout, paste_checked


def slots(count, boat, stacked):
    """由近到远的中心、目标直径与露出比例。窄纸托的斜边减少两侧的安全宽度。"""
    span = 0.72 if boat else 0.85
    if count == 1:
        return [(0.49, 0.55, 0.94)]
    if count >= 3 and not stacked:
        return [
            (0.5 + span * ((i + 0.5) / count - 0.5), span / count, 1 - 0.14 * (i % 2))
            for i in range(count)
        ]
    dx = span * 0.198
    front = [
        (0.5 - dx, span * 0.535, 0.82 if stacked else 1),
        (0.5 + dx, span * 0.518, 0.68 if stacked else 0.81),
    ]
    if count == 3:
        return [*front, (0.535, span * 0.535, 0.955)]
    if count == 4:
        return [*front, (0.5 - span * 0.14, span * 0.463, 1), (0.5 + span * 0.142, span * 0.452, 1)]
    return front


def cap_depth(tile):
    """原始弧面下方仅沿连续、无遮挡的两肩延伸，最深不超过直径的 63%。"""
    alpha = np.asarray(tile.getchannel("A")) > 248
    w = tile.width
    safe = round(0.53 * w)
    if tile.height < safe:
        raise UnsafeLayout("缺少完整上弧。")
    for line in alpha[safe : min(len(alpha) - 3, round(w * 0.63))]:
        hits = np.flatnonzero(line)
        if len(hits) < 0.81 * w or hits[-1] - hits[0] + 1 - len(hits) > w * 0.015:
            break
        safe += 1
    return safe


def arrange(tiles, width, height, cut, light, boat, partial, stacked):
    yy = np.arange(height)[:, None]
    taken = Image.new("L", (width, height))
    result = []
    n = len(tiles)
    for i, (tile, (center, ratio, fraction)) in enumerate(
        zip(tiles, slots(n, boat, stacked), strict=True)
    ):
        rear = stacked and i >= 2
        if light.direction < 0:
            center = 1 - center
        diameter = round(width * ratio)
        w = min(diameter, round(2.1 * tile.width))
        if w < 84 or w < diameter * 0.76:
            raise UnsafeLayout("食品实拍尺寸不适合分层。")
        if partial:
            safe = cap_depth(tile)
            tile = tile.crop((0, 0, tile.width, safe))
        h = round(w * tile.height / tile.width)
        if h < 40 or h > width:
            raise UnsafeLayout("实拍纵横比与器皿不匹配。")
        piece = tile.resize((w, h), Image.Resampling.LANCZOS)
        x = round(width * center) - w // 2
        ends = cut[x : x + w]
        # 每列从前沿到最前面一颗食物之间必须连续不透明，不能把后排的底部露出来。
        ceiling = ends
        if rear:
            front = np.asarray(taken)[:, x : x + w]
            opening = (yy < ends) & (front < 128)
            ceiling = height - np.argmax(opening[::-1], axis=0)
        depth = round((h - 2) * fraction * (1 if partial else 0.81))
        top = max(3, int(ceiling.max()) - depth)
        shown = min(h, height - top)
        if shown < 36 or x < 0 or x + w > width or (partial and top + h <= int(ceiling.max())):
            raise UnsafeLayout("前景不足以遮挡实拍缺口。")
        piece = piece.crop((0, 0, w, shown))
        src = np.array(piece.getchannel("A"))
        # 重采样边缘的低透明度振铃不能当成前景，否则两层交接处会产生细碎漏光。
        src[src < 128] = 0
        bounds = (x, top, x + w, top + shown)
        distance = ends - np.arange(top, top + shown, dtype="f")[:, None]
        foreground = np.asarray(taken.crop(bounds))
        if partial and np.any((distance[-1] > 0) & (foreground[-1] < 128) & (src[-1] > 0)):
            raise UnsafeLayout("食品下沿未完全遮挡。")
        # 与前排相交的源像素仅归前排。修改灯光前先绑定真实可见掩膜。
        src[(foreground > 0) | (distance <= 0)] = 0
        if np.count_nonzero(src > 192) < 0.24 * w * min(h, w):
            raise UnsafeLayout("实物互相遮挡过多。")
        piece.putalpha(Image.fromarray(src))
        near = field(
            taken, max(w * 0.035, 2), round(w * 0.041 * light.direction), -round(w * 0.021)
        )
        lit = illuminate_food(piece, distance, near[top : top + shown, x : x + w], light, w)
        verify_exposure(piece, lit)
        mask = piece.getchannel("A")
        taken.paste(255, bounds, mask)
        result.append((lit, bounds))
    return result, taken


def still(bg, c, tiles, report, light, *, partial):
    boat = c.serving == "boat"
    tray = prop(boat)
    x, y, r, b = c.tray
    if not 1 <= len(tiles) <= 4 or c.serving not in ("plate", "boat"):
        raise UnsafeLayout("缺少适用的器皿与实物。")
    # 一件实拍最多出现一次。优先前后排，其次错落单排，再减小整体尺寸。
    found = None
    for width in range(r - x, 227, -32):
        tall = round(width * tray.height / tray.width)
        height = b - y
        if height <= tall:
            continue
        cut = (height - tall) + np.floor(width * lip(np.arange(width) / width, boat)).astype(int)
        for stacked in [True, False] if len(tiles) >= 3 else [False]:
            try:
                found = arrange(tiles, width, height, cut, light, boat, partial, stacked)
            except UnsafeLayout:
                continue
            break
        if found:
            break
    if not found:
        raise UnsafeLayout("没有通过遮挡检查的摆盘。")
    ready, food = found
    left = (x + r - width) // 2
    top = b - tall
    obj = tray.resize((width, tall), Image.Resampling.LANCZOS)
    if light.direction < 0:
        obj = ImageOps.mirror(obj)
    inner = np.arange(height - tall, height)[:, None] < cut
    colors = [
        np.asarray(item)[:, :, :3][np.asarray(item.getchannel("A")) > 192].mean(0)
        for item, _ in ready
    ]
    obj = finish_vessel(
        obj,
        light,
        boat,
        inner,
        food.crop((0, height - tall, width, height)),
        np.mean(colors, axis=0),
    )
    silhouette = food.copy()
    silhouette.paste(255, (0, height - tall, width, height), obj.getchannel("A"))
    ground_vessel(
        bg,
        (left, top, left + width, b),
        obj,
        silhouette,
        light,
        report,
        len(ready),
        boat,
        c.product,
        2 if stacked else 1,
    )
    bg.paste(obj, (left, top), obj)
    report.props.append("折纸托" if boat else "橙釉陶碗")
    if partial:
        report.props.append("袋内局部实拍")
    return [
        paste_checked(bg, item, (left + l, y + t, left + u, y + v)) for item, (l, t, u, v) in ready
    ]
