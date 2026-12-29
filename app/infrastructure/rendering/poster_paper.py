"""空景与印刷装饰。装饰层不读取参考商品，商品及取景窗在交付前单独校验。"""

from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.domain.design.models import SIZE, Style
from app.infrastructure.lighting.studio_light import studio_light


def paper(image, amount=4):
    # 保持同一版面可复现，改字时不改变背景。
    noise = np.random.default_rng(27).normal(0, amount, (SIZE, SIZE)).astype(np.int16)
    data = np.asarray(image, dtype=np.int16) + noise[:, :, None]
    return Image.fromarray(np.uint8(data.clip(0, 255)))


def sunlit(style, sample):
    tint = {
        Style.WARM: ("#ffefe0", "#e8ac78", "#ffdfb9"),
        Style.COOL: ("#effaff", "#83bdd6", "#d1ecfa"),
        Style.GARDEN: ("#faf6d8", "#b8c886", "#eff0c6"),
    }
    # 与通用合成器相同，只有通过空景质检的光色可以参与布景。
    light = studio_light(style, sample)
    base, dark, floor = tint[style]
    y, x = np.mgrid[0:1:800j, 0:1:800j].astype(np.float32)
    axis = x - y * 0.84
    rays = np.exp(-(((axis + 0.05) / 0.07) ** 2)) + 0.64 * np.exp(-(((axis - 0.18) / 0.032) ** 2))
    shade = np.clip(0.2 + 0.65 * x + 0.28 * y - 0.55 * rays, 0, 1)
    wall = Image.composite(
        Image.new("RGB", (800, 800), dark),
        Image.new("RGB", (800, 800), base),
        Image.fromarray(np.uint8(shade * 182)),
    ).resize(light.size)
    table = Image.new("RGB", light.size, floor)
    mask = Image.new("L", light.size)
    d = ImageDraw.Draw(mask)
    d.ellipse((-1700, 1150, 2780, 2400), 255)
    wall.paste(table, mask=mask.filter(ImageFilter.GaussianBlur(6)))
    wall = Image.blend(wall, light, 0.18 if sample else 0.09)
    # 侧光投影止于台面，包装自身仍带接触阴影。
    mask = Image.new("L", wall.size)
    ImageDraw.Draw(mask).ellipse((910, 1260, 2020, 1470), 128)
    wall.paste("#955a2c", (0, 0, SIZE, SIZE), mask.filter(ImageFilter.GaussianBlur(35)))
    return paper(wall, 2.5)


def comic():
    y, x = np.mgrid[0:1:800j, 0:1:800j].astype(np.float32)
    glow = np.clip(1 - 1.6 * ((x - 0.67) ** 2 + (y - 0.46) ** 2), 0, 1)
    yellow = Image.composite(
        Image.new("RGB", (800, 800), "#fff1b2"),
        Image.new("RGB", (800, 800), "#f5a82b"),
        Image.fromarray(np.uint8(glow * 255)),
    )
    bg = yellow.resize((SIZE, SIZE))
    d = ImageDraw.Draw(bg)
    d.polygon(((0, 1150), (1600, 817), (1600, 1600), (0, 1600)), "#0b4847")
    for j in range(116):
        for i in range(116):
            u, v = 14 * i + (j % 2) * 7, 14 * j
            strength = max(
                0,
                1
                - min(u + v * 0.55, SIZE - u + v * 0.84, u + SIZE - v, SIZE - u + (SIZE - v) * 0.64)
                / 420,
            )
            r = round(4.3 * strength)
            if r:
                d.ellipse((u - r, v - r, u + r, v + r), "#ec9e29" if v < 810 else "#367069")
    return paper(bg, 7)


def branch(bg, base, end, depth):
    # 叶片沿茎的法线展开。每片叶的两侧分别绘制叶面、主脉和支脉。
    d = ImageDraw.Draw(bg)
    x, y = base
    dx, dy = end[0] - x, end[1] - y
    d.line((base, end), "#647944", 5)
    for n, t in enumerate((0.16, 0.34, 0.5, 0.65, 0.78, 0.9, 1)):
        sign = 1 if n % 2 else -1
        a, b = x + t * dx, y + t * dy
        u, v = (
            (dx * 0.34 - sign * dy * depth) * (1.26 - t * 0.65),
            (dy * 0.34 + sign * dx * depth) * (1.26 - t * 0.65),
        )

        def point(k, side, a=a, b=b, u=u, v=v):
            h = (sin(k * pi) ** 0.85) * side * 0.225 + 0.06 * sin(k * pi)
            return (a + k * u - h * v, b + k * v + h * u)

        for side, ink in zip(
            (-1, 1),
            (("#498056", "#70a561"), ("#6c9345", "#91b261"), ("#497450", "#649458"))[n % 3],
            strict=True,
        ):
            d.polygon(
                [point(i / 32, side) for i in range(33)]
                + [point(i / 32, 0) for i in range(32, -1, -1)],
                fill=ink,
            )
            for k in range(2, 10):
                d.line([point(k / 13, 0), point(k / 13 + 0.15, side * 0.95)], "#afc78c", 1)
        d.line([point(i / 32, 0) for i in range(33)], "#d4dfa3", 2)


def blossom(bg, x, y, size):
    petals = Image.new("RGBA", (size * 2, size * 2))
    d = ImageDraw.Draw(petals)

    def radial(angle, r):
        return size + r * cos(angle), size + r * sin(angle)

    for i in range(5):
        angle = 2 * pi * i / 5
        for j in range(18):
            r = size * (0.42 - 0.011 * j)
            outline = [radial(angle, size * 0.51)]
            for k in range(64):
                t = pi * k / 32
                a, b = radial(angle, size * 0.51 + r * cos(t))
                width = r * sin(t) * (0.69 + 0.14 * cos(t))
                outline.append((a - width * sin(angle), b + width * cos(angle)))
            d.polygon(outline[1:], (255, 255 - j // 3, 249 - j * 3))
        for j in range(-2, 3):
            d.line([(size, size), radial(angle + j * 0.095, size * 0.65)], (243, 233, 193), 1)
    for i in range(20):
        a, b = radial(pi * i / 10, size * (0.15 + 0.075 * (i % 2)))
        d.line([(size, size), (a, b)], "#d0ad42", 2)
        d.ellipse((a - 4, b - 4, a + 4, b + 4), "#e29c14")
    shade = Image.new("L", bg.size)
    shade.paste(petals.getchannel("A").point(lambda v: v // 3), (x - size + 5, y - size + 9))
    bg.paste("#516032", (0, 0, SIZE, SIZE), shade.filter(ImageFilter.GaussianBlur(12)))
    bg.paste(petals, (x - size, y - size), petals)


def botanical():
    bg = Image.new("RGB", (SIZE, SIZE), "#fdf9ed")
    d = ImageDraw.Draw(bg)
    for edge, ink in ((0, "#e2efcd"), (-55, "#bedeb9")):
        d.polygon(
            [(0, 0), (1080, 0)]
            + [
                (x, edge + 367 * (1 - x / 1080) ** 2 + 18 * sin(x / 65))
                for x in range(1080, -1, -1)
            ],
            ink,
        )
        d.polygon(
            [(0, 1600), (1600, 1600)]
            + [
                (x, 1450 - edge - 190 * (x / 1600) ** 4 + 24 * sin(x / 125))
                for x in range(1600, -1, -1)
            ],
            ink,
        )
    branch(bg, (-48, 3), (341, 48), 0.36)
    branch(bg, (12, -35), (44, 255), 0.31)
    branch(bg, (1630, 1510), (1476, 1120), 0.32)
    branch(bg, (1630, 1480), (1285, 1332), 0.28)
    branch(bg, (1610, 5), (1400, 62), 0.32)
    for info in ((90, 77, 81), (226, 60, 38), (1530, 1325, 90), (1441, 1344, 41), (1523, 49, 57)):
        blossom(bg, *info)
    return paper(bg, 3)
