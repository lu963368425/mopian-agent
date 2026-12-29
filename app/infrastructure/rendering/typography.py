"""广告标题、说明和手写字。用户字体优先，缺字时整行回退以保留字距。"""

import os
from functools import lru_cache, partial
from pathlib import Path

from PIL import ImageFont

from app.infrastructure.config import ASSETS

FONTS = {
    "regular": ("NotoSansSC-VF.ttf", 450, "Noto Sans SC · 正文"),
    "semibold": ("NotoSansSC-VF.ttf", 700, "Noto Sans SC · 粗体"),
    "heavy": ("NotoSansSC-VF.ttf", 900, "Noto Sans SC · 特黑"),
    "book": ("NotoSansSC-VF.ttf", 560, "Noto Sans SC · 中黑"),
    "display": ("ZCOOLQingKeHuangYou-Regular.ttf", None, "站酷庆科黄油体"),
    "brush": ("MaShanZheng-Regular.ttf", None, "马善政毛笔楷书"),
}
ROOT = ASSETS / "fonts"


@lru_cache(maxsize=36)
def load_face(path, weight, px):
    font = ImageFont.truetype(path, px)
    if weight:
        font.set_variation_by_axes([weight])
    return font


@lru_cache(maxsize=2048)
def missing(path, weight, char):
    probe = load_face(path, weight, 24)
    glyph = bytes(probe.getmask(char))
    return not any(glyph) or glyph == bytes(probe.getmask(chr(0x10FFFF)))


def choose(style, text):
    override = os.environ.get("STUDIO_FONT")
    options = [(Path(override), None, "指定字体")] if override else []
    for label in dict.fromkeys([style, "heavy"]):
        name, weight, display = FONTS[label]
        options.append((ROOT / name, weight, display))
    for path, weight, name in options:
        try:
            if path.is_file() and not any(
                missing(path, weight, c) for c in text if not c.isspace()
            ):
                return partial(load_face, path, weight), name
        except (ValueError, OSError):
            continue
    from app.infrastructure.rendering.compositor import font

    return lambda px: font(px, "bold"), "系统字体"
