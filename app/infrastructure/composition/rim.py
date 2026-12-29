"""前景器皿。标定空道具内沿，只让相应实拍像素在沿上方出现。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.application.product.serving import visible_arcs
from app.application.product.takes import open_take
from app.domain.design.models import StudioError
from app.infrastructure.composition.fusion import asset
from app.infrastructure.rendering.layout import UnsafeLayout, paste_checked


def prop(boat):
    # 两件空道具均为 1536×1024，曲线坐标与文件摘要绑定。
    src = asset("origami" if boat else "apricot")
    if src is None or src.size != (1536, 1024):
        raise UnsafeLayout("无法确认空器皿，改用无摆盘构图。")
    return src.crop((10, 324, 1526, 776) if boat else (10, 330, 1526, 792))


def lip(x, boat):
    d = np.abs(x - 0.5)
    if boat:
        return np.interp(d, [0, 0.10, 0.20, 0.30, 0.37, 0.50], [219, 215, 205, 188, 176, 0]) / 1516
    return (113 - 51 * (1 - np.sqrt(np.clip(1 - (d / 0.47) ** 2, 0, 1)))) / 1516


def stage(bg, c, tiles, report, *, partial):
    """食品先按前沿裁去隐藏部分，再合成。无补色、生成、复制或横向变形。"""
    boat = c.serving == "boat"
    tray = prop(boat)
    x, y, r, b = c.tray
    total = len(tiles)
    if not 1 <= total <= 4 or not (0 <= x < r <= bg.width and 0 <= y < b <= bg.height):
        raise UnsafeLayout("器皿空间不足。")
    edge = min(2.1 * min(t.width for t in tiles), (r - x) * (0.365 if boat else 0.411) * 2 / total)
    width = min(r - x, round(edge * total / (0.73 if boat else 0.82)))
    if total == 1:
        width = min(r - x, round(edge * 1.69))
    if width < 228:
        raise UnsafeLayout("摆盘实拍分辨率不足。")
    top = b - round(width * tray.height / tray.width)
    left = round((x + r - width) / 2)
    if top < y:
        raise UnsafeLayout("器皿高度不足。")
    obj = tray.resize((width, b - top), Image.Resampling.LANCZOS)
    if report.key == "right":
        obj = ImageOps.mirror(obj)
    spacing = min(0.385 if boat else 0.43, (0.75 if boat else 0.84) / total) if total > 1 else 0.57
    sign = 1 if report.key == "left" else -1
    shadow = Image.new("L", (r - x, b - y))
    ready = []
    for j, tile in enumerate(tiles):
        center = 0.5 + spacing * (j - (total - 1) / 2)
        w = round(width * spacing * (0.98 if j % 2 else 0.953))
        if w < 86 or w > 2.15 * tile.width:
            raise UnsafeLayout("食品实拍尺寸不适合当前器皿。")
        h = round(tile.height * w / tile.width)
        l = left + round(width * center) - w // 2
        cut = top + np.floor(width * lip((np.arange(w) + l - left) / width, boat)).astype(int)
        # 所有可能露出的行必须先通过弧面检查，且底部始终被实心器皿遮住。
        shown = round(w * (0.508 if j % 2 else 0.474)) if partial else round(h * 0.78)
        t = int(cut.max()) - shown
        if t < y or (cut - t).min() < 0.23 * w or shown > h - 3 or not x <= l < l + w <= r:
            raise UnsafeLayout("器皿无法遮挡实拍缺口。")
        if partial:
            tile = tile.crop((0, 0, tile.width, round(tile.width * 0.53)))
        piece = tile.resize((w, round(tile.height * w / tile.width)), Image.Resampling.LANCZOS)
        if piece.height < shown:
            raise UnsafeLayout("实拍取景尺寸不足。")
        piece = piece.crop((0, 0, w, shown))
        a = np.array(piece.getchannel("A"))
        a[np.arange(shown)[:, None] + t >= cut] = 0
        if (a > 200).mean() < 0.45:
            raise UnsafeLayout("器皿中实物的可见面积不足。")
        piece.putalpha(Image.fromarray(a))
        ready.append((piece, (l, t, l + w, t + shown)))
        shadow.paste(piece.getchannel("A"), (l - x + sign * 13, t - y + 13))
    # 接触暗部和投影限于预留区内部，保护已合成的包装层。
    pad = min(34, bg.height - b)
    area = bg.crop((x, y, r, b + pad))
    base = Image.new("L", area.size)
    for amount, offset, blur in [(114, int(width * 0.055) * sign, 16), (156, 0, 6)]:
        a = (area.width - width) // 2 + offset
        ImageDraw.Draw(base).ellipse(
            (a + width * 0.11, b - y - width * 0.053, a + width * 0.89, b - y + 5), amount
        )
        area.paste("#3f180d", (0, 0, *area.size), base.filter(ImageFilter.GaussianBlur(blur)))
    area.paste(obj, (left - x, top - y), obj)
    cols = (np.arange(area.width) + x - left) / width
    inside = np.arange(shadow.height)[:, None] + y - top < width * lip(cols, boat)
    shade = np.asarray(shadow.filter(ImageFilter.GaussianBlur(12))) * 0.48 * inside
    area.paste("#552404", (0, 0, *shadow.size), Image.fromarray(np.uint8(shade)))
    bg.paste(area, (x, y))
    report.props.append("折纸托" if boat else "橙釉陶碗")
    if partial:
        report.props.append("袋内局部实拍")
    return [paste_checked(bg, tile, rect) for tile, rect in ready]


def rim_preview(bg, folder, plan, original, c, report, illumination=None):
    if (
        c.serving not in ("plate", "boat")
        or not c.tray
        or c.indices
        or plan.production.edition < 11
    ):
        raise StudioError("食品局部缺少器皿遮挡。")
    tiles = visible_arcs(plan, original, c.rim_ids)
    for i in c.rim_ids:
        open_take(folder, plan, original, i)
    if illumination is not None:
        from app.infrastructure.composition.food_stage import still

        return still(bg, c, tiles, report, illumination, partial=True), c.rim_ids
    return stage(bg, c, tiles, report, partial=True), c.rim_ids
