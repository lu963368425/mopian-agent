"""竖版零食包装的商业套图。先设计版面，再逐层贴入有来源的实拍像素。"""

from math import pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.application.product.materials import load_material, material
from app.application.product.particles import verified_tile
from app.domain.design.art import LayoutCheck
from app.domain.design.models import SIZE, Kind, StudioError
from app.infrastructure.rendering.compositor import font
from app.infrastructure.rendering.layout import (
    UnsafeLayout,
    add_particles,
    contrast,
    paste_checked,
    product,
    verify_layers,
)
from app.infrastructure.rendering.poster_paper import botanical, comic, sunlit

RESIZE = Image.Resampling.LANCZOS


def lettering(
    bg,
    text,
    rect,
    ink,
    *,
    face="bold",
    weight=0,
    angle=0,
    left=False,
    square=False,
    features=None,
    typeface=None,
    cut_at=None,
):
    """用真实字形制作文字层，在旋转后整体适配安全框。长行自动拆分，保留所有文字。"""
    if not text:
        return None
    x, y, r, b = rect
    w, h = r - x, b - y
    lines = [text]
    if (
        (square and len(text) == 4 and all("\u3400" <= char <= "\u9fff" for char in text))
        or len(text) > 16
        or (len(text) >= 5 and h / w > 0.38)
    ):
        cut = (len(text) + 1) // 2
        if text in ("听见松弛感", "细看每一道弧线", "近看设计细节", "先挑哪一颗？"):
            cut = 2 if text != "细看每一道弧线" else 5
        elif len(text) > cut + 1 and text[cut] in "的？！，":
            cut += 1
        if len(text) % 2 and text[cut - 1] in "不来开到":
            cut -= 1
        # 在中间区域优先按短语边界换行，避免把右标点留在下一行开头。
        choices = [
            i
            for i in range(max(1, cut - 2), min(len(text), cut + 3))
            if text[i - 1] in "，、·。！ " and text[:i].strip() and text[i:].strip()
        ]
        if choices:
            cut = min(choices, key=lambda i: abs(i - len(text) / 2))
        while cut < len(text) - 1 and text[cut] in "，。！？、）》":
            cut += 1
        lines = [text[:cut], text[cut:]]
    if cut_at is not None:
        lines = [text[:cut_at], text[cut_at:]] if cut_at else [text]
    px = min(240 if typeface else 190, max(42, h // len(lines) + 12))
    face = typeface(px) if typeface else font(px, face)
    stroke = round(px * weight)
    masks = []
    for line in lines:
        bounds = face.getbbox(line, stroke_width=stroke)
        mask = Image.new("L", (bounds[2] - bounds[0], bounds[3] - bounds[1]))
        ImageDraw.Draw(mask).text(
            (-bounds[0], -bounds[1]), line, 255, font=face, stroke_width=stroke
        )
        masks.append(mask.crop(mask.getbbox()))
    width = max(m.width for m in masks)
    gap = round(px * 0.17)
    height = sum(m.height for m in masks) + gap * (len(masks) - 1)
    layer = Image.new("L", (width, height))
    ty = 0
    for m in masks:
        layer.paste(m, (0 if left else (width - m.width) // 2, ty))
        ty += m.height + gap
    if angle:
        layer = layer.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        layer = layer.crop(layer.getbbox())
    layer = ImageOps.contain(layer, (w, h), RESIZE)
    if features is not None:
        features["title_height"] = layer.height / len(lines)
        features["title_area"] = layer.height * layer.width / (SIZE * SIZE)
    tx = x if left else x + (w - layer.width) // 2
    ty = y + (h - layer.height) // 2
    box = (tx, ty, tx + layer.width, ty + layer.height)
    field = np.asarray(bg.crop(box))[np.asarray(layer) > 128]
    if not field.size:
        raise StudioError("未找到可用的文字笔画，请核对文案。")
    # 取最不利的 5% 分位值，避开印刷颗粒造成的个别异常像素。
    quantile = 95 if ink.startswith("#ff") else 5
    color = bytes(np.uint8(np.percentile(field, quantile, axis=0))).hex()
    ratio = contrast(color, ink)
    if ratio < 4.5:
        raise UnsafeLayout("背景与文案反差不足，请调整配色。")
    bg.paste(ink, box, layer)
    return ratio


def stroke_arc(draw, x, y, width, ink, angle=0):
    points = []
    for i in range(101):
        t = i / 100
        points.append((x + width * t, y - 32 * sin(pi * t) + angle * t))
    draw.polygon(
        points
        + [
            (a, b + 2 + 16 * sin(pi * (1 - i / 100)) ** 0.6)
            for i, (a, b) in enumerate(points[::-1])
        ],
        ink,
    )


def action(draw, x, y, ink):
    for dx, dy in ((-72, -40), (-32, -86), (28, -72)):
        draw.polygon(
            (
                (x + dx, y + dy),
                (x + dx + dy * 0.27, y + dy - dx * 0.27),
                (x + dx * 0.17, y + dy * 0.17),
            ),
            ink,
        )


def glint(draw, x, y, radius, ink):
    draw.polygon(
        [
            (x + radius * a, y + radius * b)
            for a, b in [
                (0, -1),
                (0.21, -0.21),
                (0.72, 0),
                (0.21, 0.21),
                (0, 1),
                (-0.21, 0.21),
                (-0.72, 0),
                (-0.21, -0.21),
            ]
        ],
        ink,
    )


def printed_photo(bg, subject, cx=1234):
    """保留原包装文字和上下文，用相纸边框明确标出放大的包装局部。"""
    w, h = 550, 396
    # 聚焦包装下半部的图案，避免重复整包缩略图。
    x, y = subject.size
    crop = subject.crop((round(x * 0.35), round(y * 0.6), round(x * 0.92), round(y * 0.815)))
    if not crop.width or not crop.height or np.mean(np.asarray(crop.getchannel("A")) > 128) < 0.75:
        crop = subject
    tile = ImageOps.fit(crop, (w, h), method=RESIZE)
    frame = Image.new("RGBA", (w + 34, h + 36), "#fff7dd")
    frame.alpha_composite(tile, (17, 18))
    photo = frame.rotate(-6, expand=True, resample=Image.Resampling.BICUBIC)
    x, y = cx - photo.width // 2, 1206 - photo.height // 2
    shade = Image.new("L", bg.size)
    shade.paste(photo.getchannel("A").point(lambda v: v // 2), (x + 15, y + 22))
    bg.paste("#001f20", (0, 0, SIZE, SIZE), shade.filter(ImageFilter.GaussianBlur(12)))
    return paste_checked(bg, photo, (x, y, x + photo.width, y + photo.height))


def lens(bg, tile, cx, cy, diameter, outline):
    size = min(diameter, round(min(tile.size) * 2.8))
    photo = ImageOps.fit(tile, (size, size), method=RESIZE)
    circle = Image.new("L", (size * 2,) * 2)
    ImageDraw.Draw(circle).ellipse((0, 0, size * 2 - 1, size * 2 - 1), 255)
    alpha = np.minimum(
        np.asarray(photo.getchannel("A")), np.asarray(circle.resize((size, size), RESIZE))
    )
    photo.putalpha(Image.fromarray(alpha))
    x, y = cx - size // 2, cy - size // 2
    box = (x, y, x + size, y + size)
    shade = Image.new("L", bg.size)
    ImageDraw.Draw(shade).ellipse((x - 12, y + 16, x + size + 20, y + size + 32), 80)
    bg.paste("#52310a", (0, 0, SIZE, SIZE), shade.filter(ImageFilter.GaussianBlur(18)))
    for pad, color in ((18, "#fffbea"), (14, outline), (10, "#fffbea")):
        ImageDraw.Draw(bg).ellipse((x - pad, y - pad, x + size + pad, y + size + pad), color)
    return paste_checked(bg, photo, box)


def pack_position(subject, region):
    x, y, r, b = region
    scale = min((r - x) / subject.width, (b - y) / subject.height)
    width, height = round(subject.width * scale), round(subject.height * scale)
    left = x + (r - x - width) // 2
    return left, b - height, left + width, b


def printed_details(bg, subject, original, candidates, copy):
    """取景框只读通过质检的实例。没有可用实例时，仍可近看包装本身。"""
    if not candidates:
        tile = ImageOps.fit(subject, (580, 580), method=RESIZE, centering=(0.5, 0.45))
        return [lens(bg, tile, 1178, 866, 604, "#7c9b53")]
    items = [verified_tile(original, p) for p in candidates]
    windows = [(1069, 720, 416), (1316, 1095, 362)] if len(items) > 1 else [(1190, 884, 602)]
    if len(items) == 2 and copy:
        d = ImageDraw.Draw(bg)
        for i, (x, y, step) in enumerate([(1405, 704, 1), (1004, 1122, -1)], 1):
            tone = items[i - 1].convert("RGB").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
            d.line((x - 90, y + 11, x + 90, y + 11), fill="#839a60", width=3)
            d.line((x - 90 * step, y + 11, x - 164 * step, y + 62), fill="#839a60", width=3)
            d.ellipse((x + step * 83 - 12, y - 32, x + step * 83 + 12, y - 8), fill=tone)
            d.text((x, y - 35), f"0{i}", font=font(72, "serif"), anchor="mm", fill="#456336")
    return [
        lens(bg, tile, x, y, size, "#7c9b53")
        for tile, (x, y, size) in zip(items, windows, strict=True)
    ]


def compose_campaign(folder, plan, shot, original, subject):
    layers = []
    ratios = []
    proof = plan.source
    copy = shot.text
    package = subject
    particles = 0

    def text(value, rect, ink, **kwargs):
        if value:
            ratios.append(lettering(bg, value, rect, ink, **kwargs))

    candidates = [p for p in proof.instances if p.status == "detail"]
    if candidates and (
        [p.box for p in candidates] != proof.particles
        or len(candidates) > 2
        or len({p.box for p in candidates}) != len(candidates)
    ):
        raise StudioError("局部取景与实拍记录不一致。")
    if shot.kind == Kind.SCENE:
        report = plan.scene_checks.get(Kind.SCENE)
        sample = folder / "background.png"
        usable = report and report.accepted and report.observed == "空景" and sample.is_file()
        bg = sunlit(plan.brief.style, sample if usable else None)
        ink = "#401e10"
        d = ImageDraw.Draw(bg)
        region = (724, 109, 1532, 1445)
        if copy:
            action(d, 163, 255, "#ce5820")
            text(copy.headline, (76, 273, 701, 620), ink, weight=0.014, left=True)
            stroke_arc(d, 89, 666, 536, "#df681e")
            text(copy.subtitle, (85, 710, 695, 776), ink, left=True)
        if proof.particles and not candidates and not plan.creative:
            bounds = pack_position(subject, region)
            layers.extend(add_particles(bg, original, proof, bounds))
            particles = len(layers)
        elif candidates and not (plan.creative and plan.creative.story.prop in ("plate", "boat")):
            # 选择可见面积最大的一个实拍位置，保留包装边界。两粒之间的中点可能是商标或日期。
            best = max(candidates, key=lambda p: verified_tile(original, p).width)
            x, y, r, b = best.box
            size = min(*original.size, round(max(r - x, b - y) * 1.1))
            x = max(0, min((x + r - size) // 2, original.width - size))
            y = max(0, min((y + b - size) // 2, original.height - size))
            layers.append(
                lens(bg, original.crop((x, y, x + size, y + size)), 366, 1120, 493, "#e29e48")
            )
            glint(d, 600, 896, 54, "#e18d22")
            glint(d, 648, 953, 26, "#fff6e1")
            glint(d, 123, 1322, 39, "#fff6e1")
            particles = 1
    elif shot.kind == Kind.FEATURE:
        bg = comic()
        d = ImageDraw.Draw(bg)
        region = (54, 74, 897, 1462)
        subject = subject.rotate(4, expand=True, resample=Image.Resampling.BICUBIC)
        ink = "#073438"
        if copy:
            action(d, 998, 199, "#e9740e")
            text(copy.headline, (906, 169, 1553, 629), ink, weight=0.017, angle=6)
            stroke_arc(d, 964, 688, 543, "#ef9d20", -66)
            stroke_arc(d, 935, 689, 531, "#fff9dc", -66)
            text(copy.subtitle, (925, 704, 1536, 813), ink, angle=5)
    else:
        bg = botanical()
        d = ImageDraw.Draw(bg)
        ink = "#133d27"
        region = (61, 130, 803, 1379)
        if copy:
            text(copy.headline, (824, 213, 1548, 384), ink, face="serif", weight=0.013, angle=2)
            stroke_arc(d, 1039, 419, 408, "#87a452", 12)
            if copy.subtitle:
                for margin, width in ((0, 5), (11, 2)):
                    d.rounded_rectangle(
                        (108 + margin, 1410 + margin, 1492 - margin, 1550 - margin),
                        64 - margin,
                        fill="#fff9e6",
                        outline="#64804a",
                        width=width,
                    )
                text(copy.subtitle, (165, 1435, 1435, 1520), ink, face="serif", weight=0.008)
    bounds = pack_position(subject, region)
    obj, pack = product(bg, subject, bounds, True)
    if shot.kind == Kind.SCENE and plan.creative and plan.creative.story.prop in ("plate", "boat"):
        from app.infrastructure.composition.props import serve

        layers.extend(serve(bg, folder, plan, original, 372, plan.creative.story.prop))
        particles = len(layers)
    if shot.kind == Kind.FEATURE:
        layers.append(printed_photo(bg, package))
    elif shot.kind == Kind.DETAIL:
        if extra := material(plan, "detail"):
            layers.append(lens(bg, load_material(folder, extra), 1178, 866, 604, "#7c9b53"))
        else:
            layers.extend(printed_details(bg, subject, original, candidates, copy))
            particles = len(candidates)
    pixels = verify_layers(bg, [pack, *layers])
    plan.checks[shot.kind] = LayoutCheck(
        bounds=bounds,
        coverage=round(sum(obj.getchannel("A").histogram()[128:]) / SIZE**2, 5),
        long_edge=max(obj.size) / SIZE,
        attempts=1,
        contrast=min(ratios, default=None),
        source_match=True,
        checked_pixels=pixels,
        particles=particles,
        crop=shot.kind == Kind.DETAIL,
    )
    return bg
