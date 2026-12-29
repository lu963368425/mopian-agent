"""按分镜和实物边界布光。背景先完成，再铺商品，任何光效都不重绘包装。"""

import numpy as np
from PIL import Image, ImageColor, ImageFilter

from app.domain.design.models import SIZE
from app.infrastructure.rendering.commercial import position
from app.infrastructure.rendering.poster_paper import paper
from app.infrastructure.rendering.studio import photo_stage


def print_field(c, frame, swatch):
    """色带跟着标题下沿、实物及取景位置移动，光纹以主体重心为原点。"""
    deep, mid, cream, gold = swatch
    v, u = np.mgrid[0:1:800j, 0:1:800j].astype("f")
    l, t, r, b = c.product
    cx, cy = (l + r) / (2 * SIZE), (t + b) / (2 * SIZE)
    theta = np.arctan2(v - cy, u - cx)
    radius = np.hypot(v - cy, u - cx)
    layers = frame.stage.layers if frame.stage else 4
    angle = frame.stage.angle if frame.stage else 28
    pattern = frame.stage.pattern if frame.stage else "rays"
    warm = c.layout == "broadside"
    bg = Image.new("RGB", (SIZE, SIZE), cream)
    position(
        bg, (0.63 if warm else 0.16) * np.clip(0.32 + 0.85 * radius, 0, 1), gold if warm else mid
    )
    # 留白区抑制纹理，对着商品的边缘加强光纹。
    x, y, end, _ = c.heading
    gap = np.hypot(
        np.maximum(0, np.maximum(x / SIZE - u, u - end / SIZE)),
        np.maximum(0, np.maximum(y / SIZE - v, v - c.caption[3] / SIZE)),
    )
    fade = np.clip(gap * 7, 0, 1)
    if pattern in ("rays", "folds", "lattice"):
        contours = np.cos(theta * (layers * 5 + 7) + np.radians(angle))
    elif pattern in ("wave", "ripple", "terrace"):
        contours = np.cos((v + 0.13 * np.sin(u * 6) + u * angle / 165) * (layers * 8 + 9))
    else:
        contours = np.cos(radius * (layers * 15 + 8))
    position(bg, (0.065 + 0.12 * np.maximum(0, contours)) * fade, cream)
    direction = 1 if cx < 0.5 else -1
    slope = direction * (0.17 + abs(c.angle) * 0.011)
    # 从取景窗中部穿过，给标题和副标留出干净背景。
    pivot = sum(c.windows[0][1::2]) / (2 * SIZE) if c.windows else 0.68
    sill = max(c.caption[3] / SIZE + 0.104 + abs(slope) / 2, min(0.78, pivot))
    offset = v - sill + slope * (u - 0.5) - 0.034 * np.cos((u - cx) * 5)
    if warm:
        position(bg, np.clip((offset + 0.018) * 430, 0, 1), gold)
        position(bg, np.clip((offset + 0.009) * 430, 0, 1), cream)
        position(bg, np.clip(offset * 430, 0, 1), deep)
        position(bg, np.clip(offset, 0, 0.55) * 0.58 * fade, mid)
    else:
        position(bg, np.clip(offset * 4, 0, 0.34) * fade, mid)
    dots = np.cos(u * SIZE * 0.37) + np.cos(v * SIZE * 0.37) > 1.15
    position(bg, dots * fade * 0.31 * np.clip((np.hypot(u - 0.5, v - 0.5) - 0.42) * 4, 0, 1), mid)
    return paper(bg, 4 if warm else 2)


def cyclorama(cam, u, v, swatch):
    """本地无缝棚。台面纹理在地平线附近压缩，远端比近端柔和。"""
    deep, mid, white, gold = [np.asarray(ImageColor.getrgb(s), dtype="f") for s in swatch]
    y0 = cam.horizon / 100
    z = np.clip((v - y0) / (1 - y0), 0, 1)
    base = 0.78 * white + 0.22 * gold
    if cam.palette in ("lagoon", "cobalt", "jade", "rose"):
        base = 0.78 * white + 0.22 * mid
    wall = base + (0.12 + 0.12 * u + 0.07 * v)[..., None] * (deep - base)
    wall += np.exp(-((u - 0.35) ** 2 + (v - 0.38) ** 2) / 0.17)[..., None] * (
        white - base + 0.05 * white
    )
    # 台面在透视投影下的纹理坐标。
    depth = 1 / (0.56 + z)
    x = (u - 0.5) * depth
    floor = 0.65 * white + 0.35 * base
    tone = 0.08 * np.sin(9 * x + 2 * depth) + 0.11 * z
    if cam.surface == "oak":
        grain = depth * 183 + np.sin(x * 4 + 3 * depth) * 3 + np.sin(x * 12)
        tone += 0.035 * np.sin(grain) + 0.017 * np.sin(2.7 * grain)
        floor = 0.55 * base + 0.28 * gold + 0.17 * deep
    elif cam.surface == "marble":
        vein = np.sin(13 * depth + 5 * x + 1.2 * np.sin(8 * x + np.cos(6 * depth)))
        tone += 0.085 * np.exp(-((vein / 0.095) ** 2))
    elif cam.surface in ("glass", "ceramic"):
        tone -= 0.21 * np.exp(-(((x - 0.3) / 0.19) ** 2))
    elif cam.surface == "satin":
        tone += 0.078 * np.cos(10 * x + np.sin(depth * 9))
    table = floor + (deep - floor) * tone[..., None]
    seam = np.clip((v - y0) * 146 + 0.5, 0, 1)[..., None]
    return Image.fromarray(np.uint8((wall * (1 - seam) + table * seam).clip(0, 255))).resize(
        (SIZE, SIZE), Image.Resampling.BICUBIC
    )


def register_floor(bg, c):
    """在多列同时出现台面前沿和底沿时，用等比取景将落脚点移回上表面。"""
    a = np.asarray(bg.convert("L").resize((640, 640)), dtype="f")
    edge = np.abs(a[2:] - a[:-2])
    ledges = []
    for x in range(24, 620, 16):
        strip = edge[:, x - 7 : x + 7].mean(axis=1)
        foot = 540 + int(strip[540:632].argmax())
        front = 437 + int(strip[437 : foot - 36].argmax())
        if strip[foot] > 42 and strip[front] > 16 and 40 < foot - front < 143:
            ledges.append(front / 640)
    if len(ledges) < 16 or np.std(ledges) > 0.05:
        return bg
    target = float(np.quantile(ledges, 0.28)) - 0.035
    factor = target * SIZE / c.product[3]
    if not 0.72 <= factor < 0.99:
        return bg
    w = round(SIZE * factor)
    return bg.crop((0, 0, w, w)).resize(bg.size, Image.Resampling.LANCZOS)


def expose(folder, plan, frame, c, photo, swatch):
    cam = plan.production.shoot
    v, u = np.mgrid[0:1:512j, 0:1:512j].astype("f")
    x = u if cam.key == "left" else 1 - u
    y0 = cam.horizon / 100
    if photo:
        # 仅使用文件摘要匹配且已通过独立复核的空景。
        bg = register_floor(photo_stage(folder, plan, frame), c)
    else:
        bg = cyclorama(cam, x, v, swatch)
        if plan.production.background == "light" and (folder / "background.png").is_file():
            with Image.open(folder / "background.png") as src:
                sample = src.convert("RGB").resize((5, 4), Image.Resampling.BOX)
            bg = Image.blend(bg, sample.resize(bg.size, Image.Resampling.BICUBIC), 0.24)
    soft = bg.filter(ImageFilter.GaussianBlur(cam.focal / 6))
    far = np.clip((y0 - v) * 2, 0, 0.83)
    bg.paste(soft, (0, 0), Image.fromarray(np.uint8(far * 255)).resize(bg.size))
    # 相同的光束在墙面和桌面的投影斜率不同。压低模型底片的二次曝光。
    axis = x - 0.69 * v + 1.47 * np.maximum(0, v - y0)
    if cam.modifier == "window":
        beams = sum(np.exp(-(((axis - p) / 0.077) ** 4)) for p in (-0.24, -0.048, 0.144))
    elif cam.modifier == "strip":
        beams = np.exp(-(((axis - 0.13) / 0.065) ** 2))
    else:
        beams = np.exp(-((x - 0.2) ** 2 + v * v) * 2)
    position(bg, (0.14 if photo else 0.38) * beams * (1 - 0.48 * v), "#fffbee")
    cx = (c.product[0] + c.product[2]) / 3200
    rim = np.exp(-((u - cx) ** 2 / 0.12 + (v - 0.49) ** 2 / 0.24))
    position(bg, rim * (0.54 if cam.backlit else 0.23), "#fffaf1")
    position(bg, np.clip((np.hypot(u - 0.52, v - 0.43) - 0.44) * 0.54, 0, 0.125), swatch[0])
    # 根据实际排字位置提亮，避免在商品另一侧人为覆盖整片底图。
    l, t, r, b = c.heading
    b = max(b, c.caption[3])
    dx = np.maximum(np.maximum(l / 1600 - u, u - r / 1600), 0)
    dy = np.maximum(np.maximum(t / 1600 - v, v - b / 1600), 0)
    position(bg, 0.36 * np.exp(-(dx * dx + dy * dy) / 0.022), swatch[2])
    return paper(bg, 1.65 if photo else 2.6)
