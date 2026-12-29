"""实拍图层下的灯光和纸面，按实际文字蒙版衡量标题与副句。"""

import re

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from app.domain.design.models import SIZE, Kind
from app.infrastructure.rendering.campaign import lettering
from app.infrastructure.rendering.layout import UnsafeLayout
from app.infrastructure.rendering.typography import choose

NAMES = {
    "contour": "轮廓图录",
    "daybreak": "斜窗柔光",
    "nocturne": "暗场轮廓光",
    "paper": "双色画报",
}
PAIRS = {
    "scene": ("nocturne", "daybreak", "paper"),
    "feature": ("nocturne", "paper", "daybreak"),
    "detail": ("daybreak", "paper", "nocturne"),
}


def art_finish(plan, shot, art, index, photo):
    p, c = plan.production, art.composition
    if (
        p.edition < 13
        or not c
        or not shot.text
        or p.unified
        or p.mood in ("pop", "garden")
        or c.tray
        or c.rim_ids
        or (plan.campaign and index == 0)
    ):
        return
    # 棚拍保留原有光源。数码、穿戴等商品的默认图鉴改用轮廓线，尊重指定布景。
    family = plan.creative.story.family
    line_study = (
        shot.kind == Kind.DETAIL
        and index == 0
        and p.mood == "auto"
        and family in ("digital", "general")
        and plan.creative.source != "vision"
        and not p.locked_palette
        and plan.brief.auto_style
    )

    if (
        index == 0
        and shot.kind in (Kind.DETAIL, Kind.SCENE)
        and not photo
        and not line_study
        and not p.repairs.get(shot.kind)
    ):
        if p.title_face == "auto":
            art.face = "book" if shot.kind == Kind.DETAIL else "heavy"
        return
    repair = p.repairs.get(shot.kind)
    offset = 1 if repair == "echo" else 0
    art.finish = "contour" if line_study and not repair else PAIRS[shot.kind][(index + offset) % 3]
    if photo or repair == "weak_type" or not p.props or shot.kind in p.omit_props:
        art.finish = "daybreak"
    if p.title_face == "auto":
        art.face = "heavy" if shot.kind == Kind.FEATURE or repair == "weak_type" else "book"
    if (
        not p.locked_palette
        and p.mood == "auto"
        and plan.brief.auto_style
        and plan.creative.source == "local"
    ):
        c.palette = {"beauty": "rose", "digital": "cobalt", "living": "oat"}.get(family, c.palette)
        if "金色纹理" == getattr(plan.marketing, "cue", ""):
            c.palette = "oat"
        elif plan.profile.color in ("绿色", "青色"):
            c.palette = "jade"
        elif plan.profile.color in ("粉色", "红色"):
            c.palette = "rose"


def surface(art, swatch, decorate):
    """在商品后方布光，保持文字区安静。不复制商品或伪造道具。"""
    c = art.composition
    deep, mid, cream, accent = (np.array(ImageColor.getrgb(v), dtype="f") for v in swatch)
    y, x = np.mgrid[0:1:540j, 0:1:540j].astype("f")
    l, t, r, b = np.array(c.product) / SIZE
    cx, cy = (l + r) / 2, (t + b) / 2
    u = x if cx >= 0.5 else 1 - x
    d = ((x - cx) * 0.91) ** 2 + ((y - cy) * 0.78) ** 2

    def fade(a, b, amount):
        return a + (b - a) * np.clip(amount, 0, 1)[..., None]

    if art.finish == "contour":
        # 柔光金属渐变。只在边缘保留一对镶线，标题区和实物轮廓周围不铺重复图案。
        base = fade(cream * 0.92 + mid * 0.08, mid, 0.22 * y + 0.065 * u)
        radius = np.sqrt(((x - cx) * 0.92) ** 2 + ((y - cy) * 0.79) ** 2)
        bg = fade(base, np.array([255, 255, 255]), 0.85 * np.exp(-(((radius - 0.24) / 0.19) ** 2)))
        if decorate:
            hx, hy, hr, hb = np.array(c.heading) / SIZE
            separation = np.maximum(np.maximum(hx - x, x - hr), np.maximum(hy - y, y - hb))
            mask = np.clip((separation - 0.04) * 6, 0, 1)
            arc = y - 0.735 - 0.117 * u + 0.063 * np.sin(5.4 * u - 0.3)
            silk = 0.34 + 0.29 * np.cos(u * 9 + y * 4) + 0.16 * np.sin(y * 14)
            fabric = fade(deep, mid, silk)
            bg = fade(bg, fabric, mask * np.clip(arc * 480, 0, 1))
            bg = fade(bg, accent, mask * (abs(arc + 0.008) < 0.0025))
            curl = np.hypot(u - 1.02, y + 0.2)
            bg = fade(bg, mid, mask * 0.24 * np.exp(-(((curl - 0.34) / 0.18) ** 2)))
            bg = fade(bg, cream, mask * ((abs(curl - 0.44) < 0.002) | (abs(curl - 0.46) < 0.0015)))
    elif art.finish == "nocturne":
        base = fade(deep * 0.32, deep * 0.65, 1 - y)
        lamp = np.exp(-d / 0.084)
        bg = fade(base, mid * 0.64 + cream * 0.36, lamp * 0.85 if decorate else lamp * 0.48)
        if decorate:
            bg = fade(bg, accent, np.exp(-(((y + 0.32 * u - 0.93) / 0.082) ** 2)) * 0.12 * u)
            bg += np.exp(-(((y - b) / 0.075) ** 2))[..., None] * 12
    elif art.finish == "paper":
        base = fade(cream * 0.96 + mid * 0.04, cream * 0.78 + mid * 0.22, 0.6 * y + 0.4 * u)
        # 裁纸弧与实际商品轴线相呼应。
        edge = np.sqrt(((x - cx) * 0.92) ** 2 + ((y - cy) * 0.84) ** 2)
        radius = min(0.48, max(0.27, (b - t) * 0.48))
        bg = fade(
            base, mid, 0.22 * (edge < radius) + 0.08 * np.exp(-(((edge - radius) / 0.03) ** 2))
        )
        if decorate:
            bg = fade(bg, deep, 0.10 * (y + 0.24 * u > 0.96))
            bg = fade(bg, cream, 0.85 * (abs(edge - radius - 0.024) < 0.0016))
    else:
        base = fade(cream, mid, 0.06 + 0.15 * u + 0.11 * y)
        light = np.exp(-d / 0.077)
        bg = fade(base, np.array([255, 253, 249]), light * 0.85)
        if decorate:
            line = u + 0.64 * y
            shadow = 0.60 * np.exp(-(((line - 0.34) / 0.065) ** 2)) + np.exp(
                -(((line - 1.15) / 0.18) ** 2)
            )
            bg = fade(bg, deep, 0.14 * shadow)
            bg = fade(bg, cream, 0.32 * np.exp(-(((line - 0.68) / 0.13) ** 2)))
            bg = fade(bg, cream, 0.38 * np.clip((y - b + 0.118) * 95, 0, 1))
    # 固定的纸纹让同一版面可重放。
    grain = np.random.default_rng(172).normal(0, 1.15, (540, 540, 1))
    return Image.fromarray(np.clip(bg + grain, 0, 255).astype("uint8")).resize(
        (SIZE, SIZE), Image.Resampling.BICUBIC
    )


def line_break(text):
    """在节奏点换行，避免行首标点、孤字及拆开连续数字或常见双字词。"""
    protected = "渐变|瓶肩|键帽|粉橙|银灰|包面|拉链|墨黑|莓紫|镜头|提带|跑道|主角|队友|袖口|唱片|包装|场景|行间|轮流|上号|指尖|姿态|放下|试色|落在|入镜|上肩|下班|分钟|时间|换个|喝水|快门|还是|立刻|赶得|瓶身|自己|行李|眼前|早晨|吃饭|浅粉|深色|抬手|上班|还是|工位|切成|勾出|划过|之外|穿过|藏着|开场|提带|上衣|周末|空出|一件|桌角|浅色|宽松|洗漱|旅行|上镜|指针|地方|镜头|圈出|礼盒|喝水|初次|圆润|耳边|通勤|舞台|指尖|独奏|位置|耳罩|耳畔|袖口|沿途|穿搭|主场|一首|清晨|一对|最后|一笔|金纹|手边|桌面|掌心|留给|客厅|头顶|暗处|时刻|时间|心情|眼前|见面|猫耳|一刻|一段|下班|节奏|光标|轮廓|从容|之间|旋律|清晨|今天|灵感|肌肤|色彩|午后|一起|一口|行程|明暗|沿着|颜色|左右|包装|旅途|朋友|喜欢"
    bad = {s.start() + 1 for s in re.finditer(protected, text)}
    pivots = (
        "最后",
        "也有",
        "有没有",
        "一起",
        "每一",
        "一个",
        "不用",
        "带上",
        "有了",
        "搭出",
        "换个",
        "换种",
        "照着",
        "藏着",
        "圈出",
        "切成",
        "从",
        "划过",
        "背上",
        "在哪",
        "出发",
        "一抹",
        "留给",
        "镜头",
        "背面",
        "耳边",
        "这份",
        "还在",
        "一段",
        "听成",
        "照顾",
        "宽松",
        "排进",
        "开场",
        "上肩",
        "想听",
        "轮廓",
        "怎么",
        "约成",
        "带到",
        "换一",
        "变成",
        "也能",
        "还没",
        "露出",
        "亮出",
        "一双",
        "一枚",
    )
    scores = []
    for i in range(2, len(text) - 1):
        if (
            text[i] in "，。、？！…）》：· "
            or text[i - 1] in "《（"
            or not text[:i].strip()
            or not text[i:].strip()
        ):
            continue
        penalty = (
            abs(i * 2 - len(text))
            + 12 * (i in bad)
            + 4 * (text[i - 1] in "把一也让在有到和从给都想还")
            + 5 * (text[i] in "的着")
        )
        penalty += 8 * (text[i - 1].isascii() and text[i].isascii())
        if text[i - 1] in "，。！？、 ":
            penalty -= 4
        if text[i:].startswith(("一", "也", "在", "让", "从", "把", "留给", "听成")):
            penalty -= 2
        if text[i:].startswith(pivots):
            penalty -= 4
        scores.append((penalty, i))
    return min(scores)[1] if scores else 0


def print_copy(bg, shot, art, features, swatch):
    from app.infrastructure.rendering.studio import quietness

    c = art.composition
    tx = shot.text
    x, y, r, b = c.heading
    a, t, u, v = c.caption
    if r <= x or b <= y or (tx.subtitle and (u <= a or v <= t)):
        raise UnsafeLayout("标题或副句缺少安全区。")
    ink = "#fffaf2" if art.finish == "nocturne" else swatch[0]
    left = c.flow in ("column", "orbit", "diagonal") and abs(x - a) < 48 and not c.footer
    face = art.face
    if face == "book":
        face = "semibold"
    head, name = choose(face, tx.headline)
    features.update(font_name=name, quiet=quietness(bg, c.heading))
    cut = line_break(tx.headline) if (c.lines == 2 or (b - y) > 0.48 * (r - x)) else 0
    if not cut and (b - y) > 0.65 * (r - x) and len(tx.headline) == 4:
        cut = 2
    ratios = [
        lettering(
            bg, tx.headline, c.heading, ink, left=left, typeface=head, features=features, cut_at=cut
        )
    ]
    if tx.subtitle:
        font, _ = choose("regular", tx.subtitle)
        top = features["title_height"]
        height = min(61, int(0.51 * top))
        if height < 1:
            raise UnsafeLayout("主标题不可读。")
        subcut = (
            line_break(tx.subtitle)
            if len(tx.subtitle) * min(41, height) > u - a and v - t >= 82
            else 0
        )
        h = min(v - t, round(height * (2.13 if subcut else 1)))
        if c.footer:
            t += (v - t - h) // 2
        body = {}
        ratios.append(
            lettering(
                bg,
                tx.subtitle,
                (a, t, u, t + h),
                ink,
                left=left,
                typeface=font,
                features=body,
                cut_at=subcut,
            )
        )
        features["caption_height"] = body["title_height"]
        if 44 <= t - b <= 115 and left and art.finish == "paper":
            position = (b + t) // 2
            ImageDraw.Draw(bg).line(
                (a, position, a + min(94, (u - a) // 4), position), fill=ink, width=5
            )
    return ratios
