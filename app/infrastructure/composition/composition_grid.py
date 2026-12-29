"""由实物比例、标题长度和分镜约束解出互不相交的标题、商品与取景区域。"""

import numpy as np
from PIL import Image

from app.domain.design.models import SIZE


def illuminate(image, frame):
    if not frame.light_axis:
        return image
    v, u = np.mgrid[0:1:360j, 0:1:360j].astype(np.float32)
    cx = {"left": 0.27, "center": 0.5, "right": 0.73}[frame.anchor]
    if frame.light_axis == "halo":
        radius = np.hypot(u - cx, (v - 0.45) * 0.9)
        power = 0.34 * np.exp(-4 * radius**2) + 0.32 * np.exp(-(((radius - 0.37) / 0.012) ** 2))
    elif frame.light_axis == "window":
        t = u - 0.46 * v
        power = 0.29 * np.clip(np.cos(16 * t) + 0.64, 0, 1) * np.clip(1.8 - 2 * v, 0, 1)
    else:
        power = 0.31 * np.exp(-(((u + v * 0.74 - 0.84) / 0.18) ** 2))
    mask = Image.fromarray(np.uint8(255 * power)).resize(image.size, Image.Resampling.BICUBIC)
    image.paste("#fffdf6", (0, 0, *image.size), mask)
    return image


def regions(frame, text, subject, *, inset, variant):
    right = frame.anchor == "right"
    scale = round(SIZE * (frame.scale or 86) / 100)
    gap = 46
    # 两版沿相同分镜尝试不同留白，显式指定的主体方向在两版中都要保留。
    shift = round((frame.lift or 0) * SIZE / 100) + (26 if variant else 0)
    subtitle = bool(text and text.subtitle)
    if frame.anchor == "center":
        top = max(52, 76 + shift // 2)
        margin = 260 if frame.setting == "botanical" else 92
        h = 146 if subtitle else 175
        title = (margin, top, SIZE - margin, top + h)
        sub = (148, top + h + 22, SIZE - 148, top + h + 90)
        start = (sub[3] if subtitle else title[3]) + gap if text else 60
        span = min(1480, scale - variant * 52)
        region = ((SIZE - span) // 2, max(start, 1490 - span), (SIZE + span) // 2, 1490)
        return region, title, sub, 800

    # 实物不拉伸，窗口及前景道具需要至少 710 像素宽的独立区域。
    aspect = subject.width / subject.height
    width = round(SIZE * (frame.split or 52) / 100) - 54
    width = max(666, min(width + variant * 42, scale, 835 if inset else 980))
    width = min(width, max(690, round(scale * aspect) + 36))
    edge = 56
    x = SIZE - edge - width if right else edge
    bottom = 1500 if not inset else 1470
    region = (x, max(56, bottom - scale + variant * 38), x + width, bottom)
    a, b = (70, x - gap) if right else (x + width + gap, 1530)
    center = (a + b) // 2
    top = max(126, (160 if inset else 241) + shift)
    if inset:
        top = min(226, top)
    n = len(text.headline) if text else 0
    h = min(360, round((b - a) * 0.55)) if n > 4 else 229
    title = (a, top, b, top + h)
    sub = (a, top + h + 39, b, top + h + 129)
    return region, title, sub, center
