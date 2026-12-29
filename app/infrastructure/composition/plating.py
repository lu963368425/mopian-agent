"""以餐盘内沿和实物轮廓约束摆放，按景深排序，禁止复制、补全或重绘食品。"""

from math import sqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.application.product.takes import open_take
from app.domain.design.models import StudioError
from app.infrastructure.composition.props import dish, portions
from app.infrastructure.rendering.layout import UnsafeLayout, paste_checked


def pack(tiles, box, *, boat=False):
    """搜索最大清晰尺寸。用实际 alpha 轮廓检测相邻食物，远处较小。"""
    x, y, r, b = box
    w, h = r - x, b - y
    size = min(round(w * 0.36), round(h * 0.49), round(w * 0.77 / sqrt(len(tiles))))
    for edge in range(size, 53, -9):
        occupied = Image.new("L", (w, h))
        items = []
        for i, tile in enumerate(tiles):
            # 最先落在盘子后方，再向前排开，避免整齐等距的悬空感。
            best = None
            for depth in (-1, -0.45, 0.28, 0.86):
                limit = min(round(edge * (1 + 0.082 * depth)), round(max(tile.size) * 2.1))
                obj = ImageOps.contain(tile, (limit, limit), Image.Resampling.LANCZOS)
                contact = round(
                    h * ((0.57 if boat else 0.659) + depth * (0.128 if boat else 0.118))
                )
                top = contact - obj.height
                if top < 0:
                    continue
                visible = np.asarray(obj.getchannel("A")) > 0
                for dx in range(-7, 8):
                    center = round(w * (0.5 + dx * 0.045))
                    if (dx * 0.045 / 0.39) ** 2 + (depth * 0.65) ** 2 > 1:
                        continue
                    left = center - obj.width // 2
                    rect = (left, top, left + obj.width, contact)
                    if (
                        left < 4
                        or rect[2] > w - 4
                        or (np.asarray(occupied.crop(rect))[visible] > 0).any()
                    ):
                        continue
                    target = -0.82 if i % 2 == 0 else 0.66
                    loss = abs(dx + (-1 if i % 2 else 1) * 1.5) + abs(depth - target) * 1.4
                    if best is None or loss < best[0]:
                        best = (loss, obj, rect)
            if not best:
                break
            _, obj, rect = best
            mask = obj.getchannel("A").point(lambda v: 255 if v else 0)
            occupied.paste(255, rect, mask.filter(ImageFilter.MaxFilter(5)))
            l, t, u, v = rect
            items.append((obj, (x + l, y + t, x + u, y + v)))
        if len(items) == len(tiles):
            return sorted(items, key=lambda item: item[1][3])
    raise UnsafeLayout("无法在器皿内完整放下实拍。")


def vessel(bg, box, boat, report):
    x, y, r, b = box
    w, h = r - x, b - y
    cx = (r + x) // 2
    sign = 1 if report.key == "left" else -1
    for blur, dx, opacity in [(27, round(w * 0.058) * sign, 95), (10, 0, 105)]:
        a = Image.new("L", bg.size)
        ImageDraw.Draw(a).ellipse(
            (cx - w * 0.38 + dx, b - h * 0.23, cx + w * 0.38 + dx, b + 5), opacity
        )
        bg.paste("#391906", (0, 0), a.filter(ImageFilter.GaussianBlur(blur)))
    if not boat:
        # 陶瓷内沿、镜面与底足同向受光。先画在独立层，适配当前版面。
        base = Image.new("RGBA", (572, 316))
        dish(base, 286, 158)
        if sign < 0:
            base = ImageOps.mirror(base)
        height = min(round(w * 0.54), round(h * 0.69))
        base = base.resize((w, height), Image.Resampling.LANCZOS)
        bg.paste(base, (x, b - height), base)
    else:
        # 后侧折纸、两道折痕和前侧三角纸面。真实食品在内沿上方。
        d = ImageDraw.Draw(bg)
        ltip, rtip = (x, y + 0.31 * h), (r, y + 0.31 * h)
        left, right = (x + 0.19 * w, b), (x + 0.81 * w, b)
        valley = (cx, y + 0.72 * h)
        d.polygon([ltip, (cx, y + 0.47 * h), rtip, right, left], "#bd8850")
        d.polygon([left, right, valley], "#f8dca7")
        colors = ["#ffeac3", "#efd2a0"]
        for i, (tip, foot) in enumerate(((ltip, left), (rtip, right))):
            d.polygon([tip, foot, valley], colors[i if sign == 1 else 1 - i])
            d.line([tip, valley, foot], "#fff6dc", 4)
            d.line([tip, foot], "#ffeac3", 3)
    report.props.append("纸托" if boat else "陶盘")


def plate(bg, folder, plan, original, c, report, illumination=None):
    # portions 独立核对整粒资格。实拍清单再核对每次选用的具体像素。
    tiles = portions(folder, plan, original)
    ids = [i for i, t in enumerate(plan.production.takes) if t.use == "whole"]
    if not ids or len(ids) != len(tiles):
        raise StudioError("摆盘与实拍清单不一致。")
    for i, tile in zip(ids, tiles, strict=True):
        actual = open_take(folder, plan, original, i)
        if actual.size != tile.size or actual.tobytes() != tile.tobytes():
            raise StudioError("摆盘实物来源不一致。")
    if illumination is not None:
        from app.infrastructure.composition.food_stage import still

        return still(bg, c, tiles, report, illumination, partial=False), ids
    if plan.production.edition >= 11 and c.scenery in ("morning", "festival"):
        from app.infrastructure.composition.rim import stage

        return stage(bg, c, tiles, report, partial=False), ids
    boat = c.serving == "boat"
    ready = pack(tiles, c.tray, boat=boat)
    vessel(bg, c.tray, boat, report)
    shade = Image.new("L", bg.size)
    draw = ImageDraw.Draw(shade)
    delta = 1 if report.key == "left" else -1
    for _, (x, y, r, b) in ready:
        offset = delta * (r - x) * 0.075
        draw.ellipse((x + offset, b - 18, r + offset, b + 8), 145)
    bg.paste("#62290c", (0, 0), shade.filter(ImageFilter.GaussianBlur(10)))
    return [paste_checked(bg, tile, rect) for tile, rect in ready], ids
