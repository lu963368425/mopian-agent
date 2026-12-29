"""按实物比例、取景与色板打光。标题区单独保护，实物始终在背景之后绘入。"""

import numpy as np
from PIL import Image, ImageColor

from app.domain.design.models import SIZE, Kind


def vault(plan, kind, c, swatch, decorate):
    board = plan.production.director
    deep, mid, cream, accent = (np.array(ImageColor.getrgb(v), dtype="f") for v in swatch)
    if board and board.swatch and not plan.production.locked_palette:
        mid = 0.72 * mid + 0.28 * np.array(board.swatch, dtype="f")
    y, x = np.mgrid[0:1:600j, 0:1:600j].astype("f")
    left, top, right, base = np.array(c.product) / SIZE
    center = (left + right) / 2
    flip = center < 0.5
    u = 1 - x if flip else x
    dx = (x - center) / max(0.18, (right - left) / 2)
    dy = (y - (base + top) / 2) / max(0.28, (base - top) / 2)

    # 实拍主体周围的渐变切面。弧度随宽高比变化。
    def tint(a, b, w):
        return a + (b - a) * np.clip(w, 0, 1)[:, :, None]

    wall = tint(cream, mid, 0.04 + 0.13 * y + 0.028 * np.cos(9 * u + 2 * y))
    capx, _capy, capr, capb = np.array(c.caption) / SIZE
    tx, ty, tr, _tb = np.array(c.heading) / SIZE
    distance = np.maximum(
        np.maximum(min(tx, capx) - x, x - max(tr, capr)), np.maximum(ty - y, y - capb)
    )
    outside = np.clip((distance - 0.008) * 14, 0, 1)
    if decorate:
        # 半透明拱窗、斜切背板、细节图的同心轮廓光。
        radius = np.hypot(dx, dy * 0.85)
        if kind == Kind.SCENE:
            field = np.hypot(dx, np.minimum(0, dy + 0.14) * 1.32)
            wall = tint(wall, mid, 0.40 * outside * np.clip((1.06 - field) * 210, 0, 1))
            wall = tint(wall, cream, 0.82 * np.exp(-(((field - 1.086) / 0.006) ** 2)) * outside)
        elif kind == Kind.FEATURE:
            plane = (
                (y + 0.46 * u - 0.91) if c.flow != "band" else y - 0.63 - 0.095 * np.cos(3.14 * x)
            )
            wall = tint(wall, mid, 0.86 * outside * np.clip(plane * 290, 0, 1))
            wall = tint(wall, accent, 0.8 * outside * np.clip(1 - abs(plane - 0.016) * 460, 0, 1))
        else:
            wall = tint(wall, deep, 0.52 * np.clip((radius - 1.02) * 52, 0, 1) * outside * u**2)
            wall = tint(wall, accent, outside * np.exp(-(((radius - 1.07) / 0.006) ** 2)))
    wall = tint(
        wall, np.array((255, 254, 248)), 0.49 * np.exp(-(((u + 0.47 * y - 0.93) / 0.14) ** 2))
    )
    floor = tint(cream, mid, 0.14 + 0.20 * u + 0.12 * np.cos(9 * x))
    horizon = base - (0.077 if kind == Kind.SCENE else 0.055)
    result = tint(wall, floor, outside * np.clip(200 * (y - horizon) + 0.5, 0, 1))
    return Image.fromarray(np.uint8(np.clip(result, 0, 255))).resize(
        (SIZE, SIZE), Image.Resampling.BICUBIC
    )
