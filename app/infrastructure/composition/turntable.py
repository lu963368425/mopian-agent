"""针孔相机与圆柱承托台。世界原点位于商品落脚点，实物为锁定视角的透明层。"""

from math import cos, radians, sin

import numpy as np
from PIL import Image, ImageColor, ImageFilter

from app.infrastructure.composition.fusion import grounded


def platform(bg, bounds, report, color, relief=True):
    x, _, r, b = bounds
    cx = (x + r) // 2
    radius = min(885, max(286, (r - x) * 0.613))
    # 按剩余空间选择支撑高度和角度，保证近端仍有可见的立面。
    angle = min(report.elevation, max(6, round(39 * (bg.height - b) / radius)))
    height = min(132, max(63, round((bg.height - b) * 0.53)))
    s, c = sin(radians(angle)), cos(radians(angle))
    focal = 3200
    left, right = max(0, int(cx - radius * 1.12)), min(bg.width, int(cx + radius * 1.12))
    top = max(0, int(b - radius * s - 16))
    base = bg.height
    v, u = np.ogrid[top:base, left:right]
    u = (u - cx + 0.5).astype("f")
    v = (v - b + 0.5).astype("f")
    # 相机坐标 (0, f*sin(a), f*cos(a))。分别求射线与顶面及立面最近的交点。
    dy = -focal * s - v * c
    dz = -focal * c + v * s
    t = -focal * s / dy
    X, Z = u * t, focal * c + dz * t
    radial = np.hypot(X, Z)
    cap = (radial <= radius) & (t > 0)
    a = u * u + dz * dz
    half_b = focal * c * dz
    disc = half_b**2 - a * ((focal * c) ** 2 - radius**2)
    root = (-half_b - np.sqrt(np.maximum(0, disc))) / a
    h = -(focal * s + root * dy)
    side = (disc >= 0) & (h >= 0) & (h < height) & ~cap
    normal = np.clip(u * root / radius, -1, 1)
    front = np.sqrt(1 - normal * normal)
    light = -1 if report.key == "left" else 1
    lit = light * normal * 0.82 + front * 0.57
    gloss = np.exp(-(((normal - light * 0.41) / 0.19) ** 2))
    shade = 0.69 + 0.24 * lit + 0.17 * gloss
    if relief:
        shade += 0.054 * np.cos(104 * np.arcsin(normal)) * (h > 14) * (h < height - 13)
    shade += 0.15 * np.exp(-(((h - 3) / 3) ** 2)) - 0.16 * np.exp(-(((height - h) / 7) ** 2))
    base_rgb = np.array(ImageColor.getrgb(color), dtype="f")
    rgb = base_rgb * shade[:, :, None]
    bronze = (h < 4) | ((h > height - 12) & (h < height - 7))
    rgb[bronze] = np.array([241, 178, 77]) * (0.8 + gloss[bronze, None] * 0.55)
    # 台面磨砂高光和边缘倒角。台面遮挡前方不可见的立面。
    radiance = (
        0.012
        + 0.18 * (0.5 + 0.5 * light * X / radius)
        + 0.26 * np.exp(-(((radial - radius + 4) / 4) ** 2))
    )
    rgb[cap] = base_rgb + (255 - base_rgb) * radiance[cap, None]
    mask = Image.fromarray(np.uint8((cap | side) * 255))
    floor = Image.new("L", bg.size)
    floor.paste(mask, (left - light * 30, top + 16))
    bg.paste(
        "#361805",
        (0, 0, *bg.size),
        floor.filter(ImageFilter.GaussianBlur(25)).point(lambda n: n * 0.44),
    )
    bg.paste(
        Image.fromarray(np.uint8(rgb.clip(0, 255))),
        (left, top),
        mask.filter(ImageFilter.GaussianBlur(0.6)),
    )
    receiver = Image.new("L", bg.size)
    receiver.paste(Image.fromarray(np.uint8(cap) * 255), (left, top))
    report.elevation = angle
    report.projection = "透视圆台"
    report.props.append("立体展台")
    return receiver


def stage_product(bg, subject, bounds, report, color, relief=True):
    receiver = platform(bg, bounds, report, color, relief)
    return grounded(bg, subject, bounds, report, receiver=receiver)
