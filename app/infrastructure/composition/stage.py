"""以连续光场、分层图形和材质绘制空景。坐标随主体锚点镜像。"""

import numpy as np
from PIL import Image, ImageColor

from app.domain.design.models import SIZE
from app.infrastructure.rendering.poster_paper import paper

# 亮部、投影、标题、强调、台面
COLORS = {
    "amber": ("#fff3d8", "#f39338", "#45200f", "#b53713", "#ffc36f"),
    "oat": ("#fff9ea", "#bd9065", "#392111", "#84471a", "#eed7b9"),
    "jade": ("#fffde8", "#90ba81", "#113825", "#427347", "#c3dfa9"),
    "lagoon": ("#edfff6", "#61bfc2", "#07373e", "#126467", "#72c6be"),
    "cobalt": ("#f4fcff", "#6796e3", "#0b214b", "#144d9c", "#adcff9"),
    "rose": ("#fff8ef", "#e0949e", "#49182b", "#a12f46", "#f5c4bf"),
    "citrus": ("#fff2ad", "#ec9c1e", "#053537", "#ad340e", "#0b5b58"),
}


def mix(a, b, weight):
    return a + (b - a) * np.clip(weight, 0, 1)[..., None]


def profile(stage, x, y, u, v):
    """图案的等高线。连续值控制阴影，周期切面形成纸艺的亮边和厚度。"""
    n = stage.layers
    kind = stage.pattern
    if kind == "arch":
        d = np.hypot(u * 0.92, np.minimum(0, v + 0.07))
        return (d - 0.205) * n * 1.85
    if kind == "orbit":
        return (np.hypot(u * 1.22, v * 0.92) - 0.24) * n * 1.86
    if kind == "rays":
        return np.arctan2(v, u) * (n + 3) / np.pi
    if kind == "lattice":
        return v * (n + 1)
    if kind == "ripple":
        return np.hypot(u, (v - 0.18) * 1.48) * n * 1.4 + 0.11 * np.sin(24 * u + 19 * v)
    if kind == "wave":
        return (y + 0.12 * np.sin(5 * x + 1.4 * v) - 0.33) * n * 1.42
    if kind == "folds":
        return (u + 0.08 * np.sin(4 * v)) * (n + 1)
    return (np.maximum(abs(u), abs(v)) - 0.22) * n * 1.8


def build_stage(frame, sample=None):
    stage = frame.stage
    # 光色只从已验收空景的二十个分区采样，不能把模型中的文字或物体贴入成品。
    size = SIZE // 2
    y, x = np.mgrid[0 : 1 : complex(size), 0 : 1 : complex(size)].astype(np.float32)
    if frame.anchor == "left":
        x = 1 - x
    center = frame.anchor == "center"
    cx = 0.5 if center else 1 - 0.005 * (frame.split or 53)
    a = np.float32(np.radians(stage.angle))
    dx, dy = x - cx, y - 0.48
    u = dx * np.cos(a) + dy * np.sin(a)
    v = dy * np.cos(a) - dx * np.sin(a)
    light, shade, _, _, floor = np.array(
        [ImageColor.getrgb(s) for s in COLORS[stage.palette]], dtype=np.float32
    )
    base = mix(light, shade, 0.14 + 0.60 * x + 0.19 * y)
    if sample:
        with Image.open(sample) as src:
            grid = src.convert("RGB").resize((5, 4), Image.Resampling.BOX)
        field = np.asarray(grid.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
        base = base * 0.63 + field * 0.37
    d = profile(stage, x, y, u, v)
    t = d - np.floor(d)
    edge = np.exp(-t * 8)
    rim = np.exp(-(((1 - t) / 0.039) ** 2))
    if stage.pattern in ("lattice", "folds", "ripple"):
        phase = np.sin(t * 2 * np.pi)
        relief = 0.105 * phase + 0.047 * np.cos(t * 4 * np.pi)
        if stage.pattern == "folds":
            relief += 0.09 * rim - 0.05 * edge
    elif stage.pattern == "rays":
        relief = np.where(t < 0.5, 0.04, -0.058).astype(np.float32)
    else:
        relief = 0.083 * rim - 0.142 * edge + 0.075 * (t - 0.5)
        if stage.pattern == "orbit":
            relief += 0.2 * np.exp(-(((t - 0.89) / 0.013) ** 2))
    wall = base * (1 + relief[..., None])
    shaft = np.exp(-(((u + 0.31) / 0.13) ** 2)) * 0.46 + np.exp(-(((u + 0.10) / 0.039) ** 2)) * 0.23
    wall = mix(wall, light, shaft)
    horizon = stage.horizon / 100
    boundary = horizon - 0.055 * (x - 0.5) * np.sin(a)
    if stage.surface == "paper":
        boundary = horizon + 0.072 * np.sin(5 * x + a)
    depth = y - boundary
    ground = mix(floor, light, 0.03 + 0.36 * shaft + 0.08 * np.cos(x * 9))
    grain = np.random.default_rng(126).standard_normal(x.shape, dtype=np.float32)
    if stage.surface == "oak":
        tex = np.sin(depth * 360 + 6 * np.sin(x * 3 + 15 * y) + 0.25 * grain) * 0.04 + 0.016 * grain
    elif stage.surface == "stone":
        tex = 0.026 * grain + 0.04 * np.sin(28 * v + np.cos(9 * u))
    elif stage.surface == "glass":
        tex = (
            0.11 * np.cos(18 * u - 3 * v)
            + 0.14 * np.exp(-depth.clip(0) * 95)
            + 0.11 * np.sin(t * np.pi)
        )
    elif stage.surface == "satin":
        tex = 0.125 * np.sin(13 * u + 3 * np.sin(v * 5)) + 0.03 * np.cos(v * 87)
    else:
        tex = 0.021 * grain + 0.065 * np.exp(-depth.clip(0) * 80)
    ground *= (1.05 - 0.15 * x + tex - 0.22 * depth)[..., None]
    canvas = mix(wall, ground, 0.5 + depth * 380)
    # 标题区压低高频图案，避免字形与图案争夺对比度。
    quiet = np.clip((0.58 - y) * 5, 0, 1) * np.clip((0.69 - x) * 4, 0, 1)
    if center:
        quiet = np.clip((0.33 - y) * 8, 0, 1)
    canvas = mix(canvas, light, quiet * 0.73)
    bg = Image.fromarray(np.uint8(canvas.clip(0, 255))).resize(
        (SIZE, SIZE), Image.Resampling.BICUBIC
    )
    return paper(bg, 3.4 if stage.surface == "paper" else 1.45)
