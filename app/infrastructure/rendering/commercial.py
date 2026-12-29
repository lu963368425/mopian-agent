"""可独立组合的商业印刷素材。所有装饰在商品和实拍窗口之前绘制。"""

from math import cos, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.domain.design.models import SIZE, Kind
from app.infrastructure.rendering.campaign import glint, lettering, stroke_arc
from app.infrastructure.rendering.layout import paste_checked
from app.infrastructure.rendering.poster_paper import blossom, branch
from app.infrastructure.rendering.typography import choose

LABELS = {
    "sidelight": "窗光摄影",
    "sunburst": "复古放射",
    "floral": "花笺图鉴",
    "linen": "亚麻纸本",
    "foil": "流光银箔",
    "ribbon": "缎带光影",
    "grain": "颗粒印刷",
    "ink": "油墨套色",
}


def position(bg, mask, ink):
    layer = Image.fromarray(np.uint8(255 * np.clip(mask, 0, 1))).resize(
        bg.size, Image.Resampling.BICUBIC
    )
    bg.paste(ink, (0, 0, *bg.size), layer)


def substrate(bg, art, frame, photo):
    """光影方向跟随排字区，色彩继承分镜。仅向摄影原景叠柔光。"""
    v, u = np.mgrid[0:1:420j, 0:1:420j].astype(np.float32)
    if frame.anchor == "left":
        u = 1 - u
    kind = art.material
    grain = np.random.default_rng(731).normal(0, 1, u.shape).astype(np.float32)
    if photo or kind == "sidelight":
        beam = u - 0.68 * v
        position(
            bg,
            0.25 * np.exp(-(((beam + 0.06) / 0.105) ** 2))
            + 0.16 * np.exp(-(((beam - 0.14) / 0.036) ** 2)),
            "#fff6ca",
        )
        position(bg, 0.085 * np.clip(1.8 * v + 0.6 * u - 1, 0, 1), "#ae6131")
    elif kind == "sunburst":
        r = np.hypot(u - 0.74, v - 0.61)
        t = np.arctan2(v - 0.61, u - 0.74)
        strength = np.clip((r - 0.16) * 2, 0, 1)
        position(bg, (np.cos(26 * t) > 0.22) * 0.135 * strength, "#fff6c1")
        position(bg, 0.13 * np.clip((v - 0.79) * 8, 0, 1), "#073834")
    elif kind == "floral":
        d = ImageDraw.Draw(bg)
        for offset, width in [(17, 3), (26, 1)]:
            d.rounded_rectangle(
                (offset, offset, SIZE - offset, SIZE - offset),
                radius=66,
                outline="#849f64",
                width=width,
            )
        # 外缘错落的枝叶，排字区不覆盖大面积深色装饰。
        if frame.anchor != "center":
            sign = 1 if frame.anchor == "right" else -1
            start = -16 if sign > 0 else SIZE + 16
            branch(bg, (start, 18), (start + sign * 238, 66), 0.28)
            blossom(bg, start + sign * 100, 94, 68)
            blossom(bg, start + sign * 214, 68, 36)
    elif kind == "linen":
        position(bg, 0.065 * (np.sin(u * 596) + np.cos(v * 718) + 2.2 + 0.4 * grain), "#fceed5")
    elif kind == "foil":
        t = 9 * u + 7.3 * v + 0.34 * np.sin(12 * v)
        position(
            bg,
            0.38 * np.maximum(np.cos(t), 0) ** 12 + 0.19 * np.maximum(np.cos(t + 0.59), 0) ** 48,
            "#f1ffff",
        )
    elif kind == "ribbon":
        t = v - 0.39 * u + 0.08 * np.sin(u * 7)
        position(
            bg,
            0.29 * np.exp(-(((t - 0.15) / 0.08) ** 2))
            + 0.51 * np.exp(-(((t - 0.26) / 0.014) ** 2)),
            "#fff7ea",
        )
    elif kind == "ink":
        position(bg, 0.11 * np.maximum(grain, 0) * np.clip(1.5 - u - v, 0, 1), "#e19138")
        d = ImageDraw.Draw(bg)
        for i in range(3):
            d.line((0, 1460 + i * 24, SIZE, 1330 + i * 24), fill="#f6d994", width=4)
    else:
        position(bg, 0.09 * np.maximum(grain, 0), "#f5e4cb")
    return bg


def burst(d, x, y, scale, ink):
    for i in range(3):
        a = -2.37 + i * 0.51
        d.polygon(
            [
                (x + cos(a) * scale * 0.25, y + sin(a) * scale * 0.25),
                (x + cos(a - 0.12) * scale, y + sin(a - 0.12) * scale),
                (x + cos(a + 0.12) * scale, y + sin(a + 0.12) * scale),
            ],
            ink,
        )


def arc_ink(draw, left, y, width, color, angle=0):
    stroke_arc(draw, left, y, width, color, angle)
    stroke_arc(draw, left + width * 0.56, y + 3, width * 0.38, color, 12)


def split_at(text):
    # 先找标点或可读词组，再按行长平衡。字符不做删改。
    if len(text) <= 4:
        return 0
    scores = []
    for i in range(2, len(text) - 1):
        if text[i] in "，。！？、）》" or not text[:i].strip() or not text[i:].strip():
            continue
        score = abs(len(text) - 2 * i)
        if text[i - 1] in "，、 " or text[i:].startswith(
            ("不想", "粒粒", "一起", "轻松", "分享", "解解")
        ):
            score -= 3
        if text[i - 1] in "不和的":
            score += 3
        scores.append((score, i))
    return min(scores)[1] if scores else 0


def draw_type(bg, plan, shot, frame, art, title, subtitle, ink, accent, features):
    d = ImageDraw.Draw(bg)
    horizontal = frame.anchor == "center"
    title_text = shot.text.headline
    note = shot.text.subtitle
    face, font_name = choose(art.face, title_text)
    body, _ = choose("book", note or title_text)
    if features is not None:
        features["font_name"] = font_name
    a, t, b, _ = title
    width = b - a
    styles = []
    tilt = 0
    cut = None
    left = not horizontal
    if not horizontal and art.frame != "none":
        cut = split_at(title_text)
        if shot.kind == Kind.DETAIL:
            if len(title_text) <= 7:
                cut = 0
            title = (a, 224, b, 410 if not cut else 538)
            line = title[3] + 42
            if art.accent == "seal":
                arc_ink(d, a + width * 0.32, line + 15, width * 0.61, accent, 10)
                glint(d, a + 27, line, 21, accent)
            subtitle = (a, line + 48, b, line + 104)
            left = False
        elif shot.kind == Kind.FEATURE:
            if art.accent == "rays":
                burst(d, a + 121, 165, 104, "#e57618")
            tilt = 5 if art.mood == "pop" else 0
            title = (a, 180, b, 622 if cut else 524)
            line = title[3] + 55
            arc_ink(d, a + 24, line, width * 0.85, accent, -18)
            subtitle = (a + 7, line + 34, b - 12, line + 119)
        else:
            title = (a, 208, b, 632 if cut else 551)
            subtitle = (a, title[3] + 76, b, title[3] + 138)
            if art.accent == "swoosh":
                stroke_arc(d, a + 6, title[3] + 48, min(208, width // 2), accent, -5)
    elif not horizontal and art.accent != "none":
        if art.accent == "rays":
            burst(d, a + 92, t - 4, 83, accent)
        else:
            d.line((a, t - 36, a + 96, t - 36), accent, 6)
            glint(d, a + 117, t - 36, 14, accent)
    if art.accent == "rule" and not horizontal and art.frame != "none":
        d.line((a, 56, b, 56), ink, 3)
    modern = plan.production and plan.production.edition >= 13
    auto_wrap = (
        cut is None
        and len(title_text) >= 5
        and (title[3] - title[1]) / max(1, title[2] - title[0]) > 0.38
    )
    if modern and (cut or auto_wrap):
        from app.infrastructure.rendering.editorial import line_break

        cut = line_break(title_text)
    ratios = lettering(
        bg,
        title_text,
        title,
        ink,
        typeface=face,
        weight=0.009 if art.face in ("brush", "display") else 0,
        left=left,
        angle=tilt,
        features=features,
        cut_at=cut,
    )
    styles.append(ratios)
    if note:
        extra = {}
        body_break = 0 if len(note) < 13 else split_at(note)
        if modern:
            from app.infrastructure.rendering.editorial import line_break

            x, y, r, b = subtitle
            body_break = line_break(note) if r - x < 39 * len(note) and b - y >= 80 else 0
            if features and features.get("title_height"):
                limit = features["title_height"] * 0.54 * (2 if body_break else 1)
                subtitle = (x, y, r, min(b, y + max(1, int(limit))))
        styles.append(
            lettering(
                bg,
                note,
                subtitle,
                ink,
                typeface=body,
                left=left,
                angle=tilt,
                cut_at=body_break,
                features=extra if modern else None,
            )
        )
        if modern and features is not None:
            features["caption_height"] = extra["title_height"]
    return styles


def cameo(bg, tile, cx, cy, accent):
    """横向椭圆取景，带有上下文的袋内实拍，不把部分可见的颗粒拼成整颗。"""
    w = max(2, min(572, round(tile.width * 2.4), round(tile.height * 4.8)))
    h = round(w / 2)
    x, y = cx - w // 2, cy - h // 2
    photo = ImageOps.fit(tile, (w, h), method=Image.Resampling.LANCZOS)
    mask = Image.new("L", (w * 2, h * 2))
    ImageDraw.Draw(mask).ellipse((0, 0, w * 2 - 1, h * 2 - 1), 255)
    alpha = np.minimum(
        np.asarray(photo.getchannel("A")), np.asarray(mask.resize((w, h), Image.Resampling.LANCZOS))
    )
    photo.putalpha(Image.fromarray(alpha))
    shade = Image.new("L", bg.size)
    ImageDraw.Draw(shade).ellipse((x - 6, y + 25, x + w + 41, y + h + 59), 114)
    bg.paste("#4b280d", (0, 0, SIZE, SIZE), shade.filter(ImageFilter.GaussianBlur(26)))
    d = ImageDraw.Draw(bg)
    for pad, color in [(24, "#fff3da"), (18, accent), (15, "#fff3da")]:
        d.ellipse((x - pad, y - pad, x + w + pad, y + h + pad), color)
    glint(d, x + 26, y + 8, 34, accent)
    glint(d, x + 81, y - 25, 14, accent)
    return paste_checked(bg, photo, (x, y, x + w, y + h))


def detail_trim(bg, cx, centers, ink):
    d = ImageDraw.Draw(bg)
    # 引导线在商品层以外，绝不伸进实物取景窗。
    for n, (x, y, r) in enumerate(centers):
        offset = 1 if x < cx else -1
        x0 = x + offset * (r + 42)
        x1 = x + offset * (r + 116)
        d.line((x0, y, x1, y), ink, 3)
        glint(d, x1, y, 18, ink)
        d.arc(
            (x - r - 30, y - r - 30, x + r + 30, y + r + 30),
            190 if n == 0 else 32,
            293 if n == 0 else 138,
            ink,
            4,
        )
