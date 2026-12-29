"""方形商品图的版面计算、文字测量与原图一致性检查。所有坐标以 1600 像素为基准。"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from app.application.evaluation.scene_quality import is_food
from app.application.product.particles import verified_tile
from app.application.product.product_source import verify_cutout
from app.domain.design.art import LayoutCheck
from app.domain.design.models import SIZE, Kind, StudioError, Style
from app.infrastructure.lighting.studio_light import studio_light
from app.infrastructure.rendering.compositor import backdrop, cut_detail, font, gradient


class UnsafeLayout(StudioError):
    """只淘汰当前版式。商品来源、掩膜、素材完整性异常仍会中断交付。"""

    layout_rejected = True


@dataclass(frozen=True)
class Placement:
    bounds: tuple[int, int, int, int]
    title: tuple[int, int, int, int] | None
    attempts: int


def placement(shape, kind, advice, copy):
    w, h = shape
    side = advice.anchor if advice else "right"
    feature = kind == Kind.FEATURE
    if w / h >= 0.75 or not copy:
        side = "center"
    elif side == "center":
        side = "right"
    if feature and copy and side != "center":
        side = "left" if side == "right" else "right"
    if kind == Kind.WHITE:
        side = "center"
        copy = None
    target = advice.height / 100 if advice else 0.90
    # 比例过小或标题区域过窄时，改用紧凑布局再算一次，不重复调用生图。
    for attempt in [1, 2]:
        if kind == Kind.WHITE or not copy:
            area = (48, 48, 1504, 1504)
        elif side == "center":
            area = (60, 362 if attempt == 1 else 318, 1480, 1160 if attempt == 1 else 1210)
        else:
            area = (64, 64, 940 if attempt == 1 else 973, 1472)
        _, y, width, height = area
        scale = min(width / w, height / h)
        available = scale * max(w, h)
        if attempt == 1 and copy:
            scale = min(scale, target * SIZE / max(w, h))
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        top = y + (height - sh) // 2
        if side == "center":
            left = (SIZE - sw) // 2
            title = (82, 48, 1518, top - 30) if copy else None
        elif side == "right":
            left = SIZE - 68 - sw
            title = (76, 80, left - 48, 718)
        else:
            left = 68
            title = (left + sw + 48, 80, 1524, 718)
        if max(sw, sh) >= 0.94 * available or attempt == 2:
            return Placement((left, top, left + sw, top + sh), title, attempt)


def palette(style, food):
    if food and style == Style.WARM:
        return ("#4b1d12", "#ad2711", "#fff0c8", "#f79623")
    return {
        Style.WARM: ("#3d2015", "#863719", "#fff4df", "#cd884b"),
        Style.COOL: ("#0b2746", "#134877", "#e8faff", "#89cce4"),
        Style.GARDEN: ("#182e20", "#285332", "#f1f5cf", "#a6ba74"),
    }[style]


def luminance(color):
    rgb = np.asarray(list(bytes.fromhex(color.lstrip("#"))), dtype=float) / 255
    return float(
        np.dot(
            np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
            [0.2126, 0.7152, 0.0722],
        )
    )


def contrast(a, b):
    x, y = sorted((luminance(a), luminance(b)))
    return round((y + 0.05) / (x + 0.05), 2)


def caption(bg, copy, rect, pal, stack=False, reverse=False, feature=False):
    """标题以真实字形框测量，安全区内等比缩放。小字使用实色底，标题使用反差描边。"""
    if not copy or not rect:
        return None
    ink, accent, pale, _ = pal
    x, y, end, bottom = rect
    wide = end - x > 1100
    center = (end + x) // 2
    title = copy.headline
    subtitle = copy.subtitle if copy.subtitle != title else ""
    two = not wide and ((stack and len(title) >= 4) or len(title) > 6)
    half = ceil(len(title) / 2)
    lines = [title[:half], title[half:]] if two else [title]
    room = (bottom - y - (112 if subtitle else 0)) // len(lines)
    d = ImageDraw.Draw(bg)
    px = min(255 if two else 190, room - 20)
    while px >= 20:
        face = font(px, "bold")
        stroke = max(1, px // 38)
        outline = stroke + max(4, px // 22)
        boxes = [d.textbbox((0, 0), s, font=face, stroke_width=outline) for s in lines]
        if all(b[2] - b[0] <= end - x and b[3] - b[1] <= room - 6 for b in boxes):
            break
        px -= 2
    else:
        raise StudioError("标题超过安全区域，请缩短标题。")
    if feature and not wide:
        y += 12
    ratios = []
    for i, (s, box) in enumerate(zip(lines, boxes, strict=True)):
        w = box[2] - box[0]
        left = center - w // 2 if wide else x
        pos = (left - box[0], y - box[1])
        fg, edge = (pale, ink) if reverse else (accent if i == 1 else ink, pale)
        d.text(pos, s, font=face, fill=fg, stroke_width=outline, stroke_fill=edge)
        d.text(pos, s, font=face, fill=fg, stroke_width=stroke, stroke_fill=fg)
        ratios.append(contrast(fg, edge))
        y += box[3] - box[1] + (4 if two else 9)
    if subtitle:
        limit = min(63 if not wide else 52, (bottom - y - 19))
        for px in range(limit, 15, -1):
            face = font(px, "bold")
            pad = round(px * 0.65)
            mid = ceil(len(subtitle) / 2)
            subs = (
                [subtitle]
                if face.getlength(subtitle) + 2 * pad + 10 <= end - x
                else [subtitle[:mid], subtitle[mid:]]
            )
            width = ceil(max(face.getlength(s) for s in subs)) + pad * 2 + 6
            height = round(px * (1.2 * len(subs) + 0.52))
            if width <= end - x and height <= bottom - y - 1:
                break
        else:
            raise StudioError("副标题超过安全区域，请缩短文案。")
        left = center - width // 2 if wide else x
        fill, text = (pale, ink) if reverse else (accent, "#ffffff")
        d.rounded_rectangle(
            (left, y, left + width, y + height),
            radius=height // 2 if len(subs) == 1 else pad,
            fill=fill,
        )
        for j, s in enumerate(subs):
            d.text(
                (left + width // 2, y + (j + 0.5) * height / len(subs)),
                s,
                font=face,
                anchor="mm",
                fill=text,
            )
        ratios.append(contrast(fill, text))
    if min(ratios) < 4.5:
        raise StudioError("标题与背景对比度不足。")
    return min(ratios)


def product(bg, subject, bounds, shadow):
    x, y, r, b = bounds
    w, h = r - x, b - y
    obj = subject.resize((w, h), Image.Resampling.LANCZOS)
    mask = obj.getchannel("A")
    if shadow:
        for spread, blur, alpha in [(w * 0.55, 33, 74), (w * 0.4, 10, 104)]:
            layer = Image.new("L", bg.size)
            cx = x + w * 0.51
            ImageDraw.Draw(layer).ellipse((cx - spread, b - 32, cx + spread, b + 8), fill=alpha)
            bg.paste("#301302", (0, 0, SIZE, SIZE), layer.filter(ImageFilter.GaussianBlur(blur)))
        shade = Image.new("L", bg.size)
        shade.paste(mask.point(lambda v: v // 5), (x + 20, y + 16))
        bg.paste("#341608", (0, 0, SIZE, SIZE), shade.filter(ImageFilter.GaussianBlur(24)))
    return obj, paste_checked(bg, obj, bounds)


def paste_checked(bg, obj, bounds):
    # 独立从合成前的背景与源图计算所有像素的预期值，包括透明包装边缘。
    mask = obj.getchannel("A")
    reference = Image.composite(obj.convert("RGB"), bg.crop(bounds), mask)
    bg.paste(obj, bounds[:2], mask)
    return bounds, reference, mask


def verify_layers(bg, layers):
    pixels = 0
    for rect, reference, mask in layers:
        visible = mask.point(lambda v: 255 if v else 0)
        diff = ImageChops.difference(bg.crop(rect), reference)
        if any(ImageChops.multiply(band, visible).getbbox() for band in diff.split()):
            raise UnsafeLayout("文字或装饰遮挡了商品，商品像素校验失败。")
        pixels += sum(mask.histogram()[1:])
    if not pixels:
        raise StudioError("未找到可验证的商品像素。")
    return pixels


def detail_windows(bg, items, start, end, bottom):
    """残缺实例以有明确边框和说明的原图取景窗展示，不能冒充整粒。"""
    width = end - start
    if width < 310 or bottom < 1330:
        return []
    cx = (start + end) // 2
    drawing = ImageDraw.Draw(bg)
    layers = []
    if len(items) == 1:
        views = [(cx, 1065, min(392, width - 46))]
    else:
        d = min(320, width - 42)
        x1, x2 = start + d // 2 + 18, end - int(d * 0.41) - 18
        dy = max(238, int(max(0, (d * 0.91 + 54) ** 2 - (x2 - x1) ** 2) ** 0.5) + 2)
        views = [(x1, 928, d), (x2, 928 + dy, int(d * 0.82))]
    for obj, (x, y, diameter) in zip(items, views, strict=True):
        diameter = min(diameter, round(obj.width * 2.8))
        left, top = x - diameter // 2, y - diameter // 2
        box = (left, top, left + diameter, top + diameter)
        for pad, color in ((14, "#fff3d6"), (10, "#963f16"), (7, "#fff3d6")):
            drawing.ellipse((left - pad, top - pad, box[2] + pad, box[3] + pad), fill=color)
        layers.append(
            paste_checked(bg, obj.resize((diameter, diameter), Image.Resampling.LANCZOS), box)
        )
    base = max(v[1] + v[2] // 2 for v in views) + 70
    label = "袋内实拍 · 局部放大"
    face = font(min(40, width // 11), "bold")
    drawing.text(
        (cx, base),
        label,
        fill="#fff4d7",
        font=face,
        anchor="mm",
        stroke_width=2,
        stroke_fill="#78300e",
    )
    return layers


def add_particles(bg, cut, proof, bounds):
    """颗粒与包装共用同一缩放比例，每个独立区域最多展示一次。"""
    x, y, r, b = bounds
    left, top, right, bottom = proof.package
    scale = min((r - x) / (right - left), (b - y) / (bottom - top))
    start, end = (70, x - 80) if x > SIZE - r else (r + 80, SIZE - 70)
    chosen = [row for row in proof.instances if row.status != "reject"]
    if proof.segmentation or proof.instances:
        if (
            [row.box for row in chosen] != proof.particles
            or not 1 <= len(chosen) <= 4
            or len({r.status for r in chosen}) != 1
        ):
            raise StudioError("颗粒筛选记录不一致。")
        items = sorted([verified_tile(cut, row) for row in chosen], key=lambda t: -t.width)
        if chosen[0].status == "detail":
            return detail_windows(bg, items[:2], start, end, b)
    else:
        # 旧版独立实物与包装必须分离。缺失掩膜时禁止把整块包装贴到袋外。
        if any(
            min(right, u) > max(left, s) and min(bottom, v) > max(top, t)
            for s, t, u, v in proof.particles
        ):
            raise StudioError("缺少袋内颗粒的分割记录。")
        items = [cut.crop(rect) for rect in proof.particles]
    layers = []
    for obj in items:
        w, h = max(1, round(obj.width * scale)), max(1, round(obj.height * scale))
        if start + w > end or b - h < 800:
            continue
        spot = (start, b - h, start + w, b)
        _, layer = product(bg, obj, spot, True)
        layers.append(layer)
        start += w + 90
    return layers


def feature_stage(subject, box, pal, group=False):
    ink, accent, pale, base = pal
    canvas = gradient(accent, ink)
    draw = ImageDraw.Draw(canvas)
    left, _, r, _ = box
    center = (left + r) // 2
    radius = (r - left) // 2 + 40
    draw.ellipse((center - radius - 35, -300, center + radius + 35, 1900), fill=base)
    draw.ellipse((center - radius, -300, center + radius, 1900), fill=pale)
    if left <= 80 and r < 1080 or r >= 1520 and left > 520:
        # 局部从本品原图读取，不从竞品中抠取。
        cx = (r + SIZE) // 2 if r < 1080 else left // 2
        radius = min(322, cx - 60, SIZE - cx - 60)
        cy = 1120
        draw.ellipse(
            (cx - radius - 13, cy - radius - 13, cx + radius + 13, cy + radius + 13), fill=base
        )
        # 组合商品取前排的细节做放大窗，避免再次展示整盒包装。
        sample = subject
        if group:
            w, h = subject.size
            side = round(min(w, h) * 0.50)
            x, y = round((w - side) * 0.8), round((h - side) * 0.75)
            sample = subject.crop((x, y, x + side, y + side))
        tile = ImageOps.fit(
            sample,
            (radius * 2, radius * 2),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.61),
        )
        clip = Image.new("L", tile.size)
        ImageDraw.Draw(clip).ellipse((0, 0, tile.width - 1, tile.height - 1), fill=255)
        canvas.paste(pale, (cx - radius, cy - radius, cx + radius, cy + radius), clip)
        canvas.paste(
            tile, (cx - radius, cy - radius), ImageChops.multiply(clip, tile.getchannel("A"))
        )
    return canvas


def compose(folder, plan, shot, subject):
    style = plan.brief.style
    verify_cutout(plan, subject)
    original = subject
    if plan.source:
        subject = original.crop(plan.source.package)
    food = is_food(plan)
    layers = []
    art = plan.references.art if plan.references else None
    advice = art.advice if art else None
    group = bool(plan.profile.foreground and plan.profile.foreground.restored)
    if group and advice:
        advice = advice.model_copy(update={"height": max(88, advice.height), "typography": "stack"})
    pal = palette(
        style, plan.profile.category == "小零食" or bool(advice and advice.foreground == "food")
    )
    check = subject.getchannel("A").getbbox()
    if not check:
        raise StudioError("未检测到有效商品主体。")
    from app.infrastructure.rendering.resolution import enhance_display

    subject = enhance_display(plan, subject.crop(check))
    detail = shot.kind == Kind.DETAIL
    feature = shot.kind == Kind.FEATURE
    white = shot.kind == Kind.WHITE
    if plan.campaign == "snack" and not white and plan.source and plan.source.food:
        from app.infrastructure.rendering.campaign import compose_campaign

        return compose_campaign(folder, plan, shot, original, subject)
    if detail:
        # 整行包装标签尽量保留在同一裁片内。限幅后直接采样，避免放大细长原图。
        bg = Image.new("RGB", (SIZE, SIZE), pal[2])
        h = 1220 if shot.text else SIZE
        bounds = (0, 0, SIZE, h)
        # 组合商品常将配件放在前排。下移局部取景，减少只放大外盒印刷图案的情况。
        obj = ImageOps.fit(
            subject,
            (SIZE, h),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.90 if group else 0.42),
        )
        attempts = 1
        # 镂空商品（耳机、提包等）中央有时是空的，此时局部改选前景密集区域。
        if sum(obj.getchannel("A").histogram()[128:]) < SIZE * h * 0.43:
            candidate = ImageOps.fit(cut_detail(subject), (SIZE, h))
            if sum(candidate.getchannel("A").histogram()[128:]) > sum(
                obj.getchannel("A").histogram()[128:]
            ):
                obj = candidate
            attempts = 2
        layers.append(paste_checked(bg, obj, bounds))
        if shot.text:
            ImageDraw.Draw(bg).rectangle((0, h, SIZE, SIZE), fill=pal[0])
        title = (80, h + 37, 1520, SIZE - 36)
    else:
        place = placement(subject.size, shot.kind, advice, shot.text)
        bounds, title, attempts = place.bounds, place.title, place.attempts
        if white:
            bg = Image.new("RGB", (SIZE, SIZE), "white")
        else:
            report = plan.scene_checks.get(shot.kind)
            sample = folder / ("feature-background.png" if feature else "background.png")
            usable = report and report.accepted and report.observed == "空景" and sample.is_file()
            # 不把生成模型返回的物体、文字或未验证的旧底片带到成品里。
            if feature and (food or not usable):
                bg = feature_stage(subject, bounds, pal, group)
            elif food or usable or report or sample.is_file():
                bg = studio_light(style, sample if usable else None, left=bounds[0] < 100)
            else:
                bg = backdrop(style)
        obj, layer = product(bg, subject, bounds, not white)
        layers.append(layer)
        if shot.kind == Kind.SCENE and plan.source and plan.source.particles:
            layers.extend(add_particles(bg, original, plan.source, bounds))
    ratio = caption(
        bg,
        shot.text if not white else None,
        title,
        pal,
        stack=feature or bool(advice and advice.typography == "stack"),
        reverse=feature or detail,
        feature=feature,
    )
    alpha = obj.getchannel("A")
    if not detail and (min(bounds[:2]) < 48 or max(bounds[2:]) > SIZE - 48):
        raise StudioError("商品超出安全边距。")
    checked_pixels = verify_layers(bg, layers)
    plan.checks[shot.kind] = LayoutCheck(
        bounds=bounds,
        coverage=round(sum(alpha.histogram()[128:]) / SIZE**2, 5),
        long_edge=max(obj.size) / SIZE,
        attempts=attempts,
        contrast=ratio,
        source_match=checked_pixels > 0,
        checked_pixels=checked_pixels,
        particles=len(layers) - 1,
        crop=detail,
    )
    return bg
