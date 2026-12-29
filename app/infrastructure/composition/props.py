"""食品摆台只创建器皿、光影。每个可见食品都必须有一个独立的实拍来源。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.application.product.materials import load_material, material
from app.application.product.particles import verified_tile
from app.domain.design.models import StudioError
from app.infrastructure.rendering.layout import paste_checked


def portions(folder, plan, original):
    extra = material(plan, "loose")
    if extra:
        source = load_material(folder, extra)
        if not 1 <= len(extra.boxes) <= 4 or len(set(extra.boxes)) != len(extra.boxes):
            raise StudioError("散装实拍记录不完整。")
        return [source.crop(box) for box in extra.boxes]
    proof = plan.source
    if proof.segmentation or proof.instances:
        rows = [p for p in proof.instances if p.status != "reject"]
        if (
            not rows
            or [p.box for p in rows] != proof.particles
            or any(p.status != "whole" for p in rows)
        ):
            raise StudioError("局部取景不能当作完整实物摆盘。")
        return [verified_tile(original, p) for p in rows]
    x, y, r, b = proof.package
    if (
        not 1 <= len(proof.particles) <= 3
        or len(set(proof.particles)) != len(proof.particles)
        or any(min(r, u) > max(x, s) and min(b, v) > max(y, t) for s, t, u, v in proof.particles)
    ):
        raise StudioError("缺少独立实物的核验记录。")
    return [original.crop(box) for box in proof.particles]


def shadow(bg, rect, strength=105, radius=18):
    mask = Image.new("L", bg.size)
    ImageDraw.Draw(mask).ellipse(rect, fill=strength)
    bg.paste("#4b270e", (0, 0, *bg.size), mask.filter(ImageFilter.GaussianBlur(radius)))


def dish(bg, x, y):
    # 釉面盘，椭圆截面分离盘壁、内沿与反光区。
    v, u = np.mgrid[-158:159, -286:287].astype("float32")
    rad = np.hypot(u / 282, (v + 16) / 110)
    outer = np.hypot(u / 278, (v + 2) / 137)
    hue = np.clip(0.39 + 0.34 * u / 280 + 0.16 * v / 110 + 0.13 * np.cos(u * 0.03), 0, 1)
    glaze = np.clip(
        0.48
        + 0.3 * v / 110
        + 0.21 * u / 280
        - 0.28 * np.exp(-(((rad - 0.72) / 0.14) ** 2))
        + 0.42 * np.exp(-(((rad - 0.975) / 0.023) ** 2)),
        0,
        1,
    )
    t = np.where(rad <= 1, glaze, 1 - hue)
    rgb = np.array([126, 54, 19]) + t[:, :, None] * [145, 171, 147]
    rgb[rad <= 1] += np.array([35, 17, 9])
    mask = np.maximum(np.clip((1 - rad) * 100, 0, 1), np.clip((1 - outer) * 100, 0, 1) * (v > 0))
    bg.paste(
        Image.fromarray(rgb.clip(0, 255).astype("uint8")),
        (x - 286, y - 158),
        Image.fromarray(np.uint8(mask * 255)),
    )


def serve(bg, folder, plan, original, cx, prop):
    tiles = portions(folder, plan, original)
    y = 1240
    shadow(bg, (cx - 226, y + 74, cx + 268, y + 153))
    if prop == "plate":
        dish(bg, cx, y)
    else:
        draw = ImageDraw.Draw(bg)
        draw.polygon(
            [
                (cx - 282, y - 142),
                (cx, y - 64),
                (cx + 282, y - 142),
                (cx + 155, y + 115),
                (cx - 155, y + 115),
            ],
            "#c28a4d",
        )
        for sign, light, shade in [(-1, "#ffe6b7", "#e4b074"), (1, "#fff7e6", "#f4c887")]:
            tip = (cx + sign * 282, y - 142)
            foot = (cx + sign * 155, y + 115)
            draw.polygon([tip, foot, (cx, y + 46)], light)
            draw.polygon([(cx, y + 46), foot, (cx, y + 115)], shade)
            draw.line([tip, (cx, y + 46)], "#fff9dc", 5)
        draw.polygon([(cx - 155, y + 115), (cx, y + 46), (cx + 155, y + 115)], "#ffe7bc")
    points = {
        1: [(0, 0)],
        2: [(-96, -20), (96, 3)],
        3: [(-150, -25), (0, 22), (150, -25)],
        4: [(-73, -113), (73, -113), (-135, 26), (18, 26)],
    }[len(tiles)]
    size = {1: 195, 2: 166, 3: 140, 4: 128}[len(tiles)]
    ready = []
    for (dx, dy), tile in zip(points, tiles, strict=True):
        item = ImageOps.contain(tile, (size, size), Image.Resampling.LANCZOS)
        x, b = cx + dx, y + dy
        shadow(bg, (x - item.width // 2, b - 20, x + item.width // 2, b + 7), 154, 9)
        left = x - item.width // 2
        ready.append((item, (left, b - item.height, left + item.width, b)))
    return [paste_checked(bg, item, box) for item, box in ready]
