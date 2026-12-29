"""按商品、光位和标题位置生成摄影与印刷布景。不在背景层生成商品。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.infrastructure.composition.fusion import asset
from app.infrastructure.rendering.commercial import position
from app.infrastructure.rendering.poster_paper import paper


def sunroom(bg, cam, c, swatch):
    deep, mid, cream, gold = swatch
    v, u = np.mgrid[0:1:480j, 0:1:480j].astype("f")
    horizon = cam.horizon / 100
    x = (c.product[0] + c.product[2]) / 3200
    s = 1 if cam.key == "left" else -1
    a = u if s == 1 else 1 - u
    if c.scenery == "arcade":
        # 渐变拱壁、侧边浮雕与台面倒影。实拍空景走独立分支。
        wall = v < horizon
        radius = np.hypot(u - x, np.minimum(v - 0.405, 0) * 0.92)
        for j in range(4):
            dist = radius - (0.26 + j * 0.046)
            position(bg, wall * 0.24 * np.exp(-(((dist - 0.012) / 0.022) ** 2)), mid)
            position(bg, wall * 0.62 * np.exp(-(((dist + 0.002) / 0.006) ** 2)), cream)
        position(bg, (~wall) * 0.25 * np.exp(-(((u - x) / 0.23) ** 2)), gold)
        rib = (0.5 + 0.5 * np.cos(a * 176)) ** 3 * wall * np.clip((np.abs(u - x) - 0.44) * 5, 0, 1)
        position(bg, 0.18 * rib, deep)
        return bg
    # 前景暖光斜切过墙与台面，树影使用本地校验过的枝叶投影。
    axis = a - 0.93 * v + 1.63 * np.maximum(v - horizon, 0)
    beams = 0.36 * np.exp(-(((axis + 0.11) / 0.06) ** 2)) + 0.24 * np.exp(
        -(((axis - 0.32) / 0.13) ** 2)
    )
    position(bg, beams * (1 - v * 0.64), cream)
    sprig = asset("sprig")
    if sprig is not None:
        cast = sprig.crop((0, 119, 233, 370)).getchannel("A").resize((799, 836))
        cast = cast.rotate(140, expand=True, resample=Image.Resampling.BICUBIC)
        if s == 1:
            cast = ImageOps.mirror(cast)
        shade = Image.new("L", bg.size)
        shade.paste(cast, (-371 if s == 1 else 1600 - cast.width + 371, -543))
        shadow = shade.filter(ImageFilter.GaussianBlur(30)).point(lambda p: p * 0.24)
        bg.paste(deep, (0, 0, *bg.size), shadow)
    # 字区保持干净，底部光斑延续桌面方向。
    position(bg, 0.15 * (v >= horizon) * np.exp(-(((axis + 0.41) / 0.103) ** 2)), gold)
    return bg


def window_light(bg, cam, c, swatch):
    """窗影在墙与台面转折。对焦处留出高光，避免把硬阴影压到文字下。"""
    deep, _, cream, _ = swatch
    v, u = np.mgrid[0:1:512j, 0:1:512j].astype("f")
    a = u if cam.key == "left" else 1 - u
    floor = np.maximum(v - cam.horizon / 100, 0)
    softness = {"strip": 0.027, "window": 0.062, "diffuse": 0.18}[cam.modifier]
    axis = a - 0.91 * v + 2.54 * floor
    bars = sum(np.exp(-(((axis - shift) / softness) ** 2)) for shift in (-0.68, -0.49, 0.21, 0.41))
    pool = np.exp(-(((axis + 0.05) / 0.49) ** 2))
    l, t, r, _ = c.heading
    d = np.hypot(
        np.maximum(0, np.maximum(l / 1600 - u, u - r / 1600)),
        np.maximum(0, np.maximum(t / 1600 - v, v - c.caption[3] / 1600)),
    )
    fade = np.clip(d * 6, 0.11, 1)
    strength = 0.05 if cam.modifier == "diffuse" else 0.15
    position(bg, fade * (strength * bars + 0.17 * a**2 + 0.07 * (1 - pool)), deep)
    position(bg, 0.31 * np.exp(-(((axis + 0.36) / (0.14 + softness)) ** 2)), cream)


def folio(c, swatch):
    deep, mid, cream, gold = swatch
    bg = Image.new("RGB", (1600, 1600), cream)
    cx = (c.product[0] + c.product[2]) // 2
    cy = (c.product[1] + c.product[3]) // 2
    v, u = np.mgrid[0:1:800j, 0:1:800j].astype("f")
    x = u - cx / 1600
    y = v - cy / 1600
    radius = np.hypot(x, y)
    a = np.arctan2(y, x)
    wash = np.clip((radius - 0.17) * 4, 0, 1)
    position(bg, 0.3 * wash * (0.65 + 0.35 * np.cos(27 * a)), gold)
    block = np.clip((np.abs(x) - 0.24) * 12, 0, 1)
    position(bg, 0.8 * block, cream)
    draw = ImageDraw.Draw(bg)
    size = min(645, round(0.54 * (c.product[2] - c.product[0])) + 65)
    for j, color in ((23, mid), (15, cream), (0, gold)):
        r = size + j
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    top = max(c.caption[3] + 86, 1035)
    if top < 1370:
        draw.ellipse((-930, top, 2510, 2410), fill=mid)
        draw.ellipse((-950, top + 20, 2540, 2620), fill=deep)
    return paper(bg, 4.9)


def poster_finish(image, c, swatch):
    # 柔和纸纹向边缘融入丝网印刷点，无需额外的生图请求。
    _, mid, cream, gold = swatch
    v, u = np.mgrid[0:1:800j, 0:1:800j].astype("f")
    x = 1 - u if c.product[0] > 800 else u
    corner = np.clip((np.hypot(x - 0.5, v - 0.52) - 0.5) * 5, 0, 1)
    dots = np.cos(500 * x) + np.cos(500 * v) > 1.2
    position(image, 0.29 * corner * dots, gold)
    if c.tray:
        l, t, r, b = c.tray
        cx = (l + r) // 2
        glow = np.exp(-((u - cx / 1600) ** 2 / 0.055 + (v - b / 1600) ** 2 / 0.015))
        position(image, 0.25 * glow, mid)
        # 两组沿托盘外侧展开的短强调线。
        d = ImageDraw.Draw(image)
        for sign in (-1, 1):
            for i in range(3):
                x0 = cx + sign * (r - l) * 0.34
                y0 = t + 48
                d.line(
                    (x0 + sign * 16 * i, y0 - i * 8, x0 + sign * (21 + 19 * i), y0 - 41 + i * 4),
                    cream,
                    6,
                )
    return image
