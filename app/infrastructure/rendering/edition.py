"""按分镜与商品比例排版，使用交付分辨率校验图层，缩略图衡量视觉平衡。"""

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from app.application.product.materials import load_material, material
from app.application.product.particles import verified_tile
from app.application.product.product_source import verify_cutout
from app.domain.design.art import Candidate, LayoutCheck
from app.domain.design.models import SIZE, Kind, StudioError
from app.infrastructure.composition.composition_grid import illuminate, regions
from app.infrastructure.composition.props import serve
from app.infrastructure.composition.stage import COLORS as STAGE_COLORS
from app.infrastructure.composition.stage import build_stage
from app.infrastructure.lighting.studio_light import studio_light
from app.infrastructure.rendering.campaign import (
    compose_campaign,
    glint,
    lens,
    lettering,
    pack_position,
    printed_photo,
    stroke_arc,
)
from app.infrastructure.rendering.layout import UnsafeLayout, paste_checked, product, verify_layers
from app.infrastructure.rendering.poster_paper import botanical, comic, paper, sunlit

# 纸面、暗部、标题和装饰线
COLORS = {
    "prism": ("#f7fcff", "#799fcf", "#0c2040", "#38619a"),
    "silk": ("#fffaf5", "#d99e9c", "#4f1729", "#a44954"),
    "linen": ("#fffced", "#a3ae93", "#25352c", "#62784b"),
    "sunlit": ("#fff7eb", "#efa750", "#401c12", "#be4913"),
    "botanical": ("#fffcec", "#93b574", "#113822", "#6e9254"),
    "comic": ("#fff1ae", "#e59c41", "#073438", "#c44a13"),
}


def accepted_light(folder, plan, shot):
    if plan.production and shot.kind == Kind.SCENE and plan.production.background == "local":
        return None
    report = plan.scene_checks.get(shot.kind)
    path = folder / ("background.png" if shot.kind == Kind.SCENE else "feature-background.png")
    return (
        path
        if report and report.accepted and report.observed == "空景" and path.is_file()
        else None
    )


def backdrop(folder, plan, shot, frame):
    sample = accepted_light(folder, plan, shot)
    if frame.stage:
        return build_stage(frame, sample)
    setting = frame.setting
    if setting == "sunlit":
        bg = sunlit(plan.brief.style, sample)
        return ImageOps.mirror(bg) if frame.anchor == "left" else bg
    if setting in ("comic", "botanical"):
        bg = comic() if setting == "comic" else botanical()
        if setting == "botanical" and frame.anchor == "right":
            bg = ImageOps.mirror(bg)
    else:
        light, shade, _, _ = COLORS[setting]
        v, u = np.mgrid[0:1:800j, 0:1:800j].astype(np.float32)
        if frame.anchor == "left":
            u = 1 - u
        if setting == "prism":
            wave = np.hypot((u - 0.79) * 0.86, (v - 0.55) * 1.1)
            intensity = 0.1 + 0.53 * v + 0.18 * u - 0.4 * np.exp(-(((wave - 0.39) / 0.1) ** 2))
            for r in (0.32, 0.335, 0.47, 0.491, 0.57):
                intensity -= 0.47 * np.exp(-(((wave - r) / 0.002) ** 2))
            intensity += 0.16 * (u + 0.72 * v > 1.03)
        elif setting == "silk":
            t = v - 0.24 * np.sin(3 * u + v * 3.5) - 0.32 * u
            intensity = 0.22 + 0.32 * v + 0.18 * np.sin(11 * t) + 0.09 * np.sin(20 * t + 0.65)
            intensity -= 0.26 * np.exp(-(((t - 0.37) / 0.044) ** 2))
        else:
            t = u + 0.55 * v
            intensity = (
                0.15
                + 0.36 * v
                + 0.13 * u
                + 0.21 * np.tanh(20 * np.sin(t * 10))
                + 0.09 * np.cos(t * 39)
            )
            intensity = np.where(v > 0.78, 0.32 + 0.2 * u, intensity)
        bg = Image.composite(
            Image.new("RGB", (800, 800), shade),
            Image.new("RGB", (800, 800), light),
            Image.fromarray(np.uint8(intensity.clip(0, 1) * 255)),
        ).resize((SIZE, SIZE))
        bg = paper(bg, 3 if setting == "linen" else 1.6)
    if sample:
        bg = Image.blend(bg, studio_light(plan.brief.style, sample, frame.anchor == "left"), 0.15)
    return bg


def pedestal(bg, bounds, frame):
    x, _, r, b = bounds
    light, shade, *_ = STAGE_COLORS[frame.stage.palette] if frame.stage else COLORS[frame.setting]
    draw = ImageDraw.Draw(bg)
    cx = (x + r) // 2
    half = max(285, (r - x) // 2 + 66)
    draw.rounded_rectangle((cx - half, b - 3, cx + half, b + 275), 64, fill=shade)
    draw.ellipse((cx - half, b - 90, cx + half, b + 105), fill=light, outline="#fffef7", width=5)
    draw.arc((cx - half, b - 68, cx + half, b + 135), 9, 171, fill=light, width=3)


def inset(folder, plan, original, subject):
    if extra := material(plan, "detail"):
        return load_material(folder, extra), 0
    parts = [p for p in plan.source.instances if p.status == "detail"]
    if parts:
        if [p.box for p in parts] != plan.source.particles:
            raise StudioError("局部取景与实拍记录不一致。")
        return max([verified_tile(original, p) for p in parts], key=lambda tile: tile.width), 1
    # 寻找有足够实物像素的位置，避开耳机、杯柄等中空区域。
    size = max(1, round(min(subject.size) * 0.66))
    alpha = subject.getchannel("A").resize((48, 48))
    area = np.asarray(alpha)
    px, py = max(
        ((i, j) for i in (24, 35, 13) for j in (24, 35, 13)),
        key=lambda t: area[t[1] - 9 : t[1] + 9, t[0] - 9 : t[0] + 9].mean(),
    )
    if "牙刷" in plan.profile.name and area[26:39, 21:39].mean() > 60:
        px, py = 34, 33
    x = min(subject.width - size, max(0, round(subject.width * px / 48 - size / 2)))
    y = min(subject.height - size, max(0, round(subject.height * py / 48 - size / 2)))
    return subject.crop((x, y, x + size, y + size)), 0


def editorial(
    folder,
    plan,
    shot,
    original,
    subject,
    frame,
    variant,
    *,
    photo=False,
    studio=False,
    features=None,
    treatment=None,
):
    from app.infrastructure.rendering.commercial import cameo, detail_trim, draw_type, substrate
    from app.infrastructure.rendering.studio import photo_stage, printed_stage, quietness, veil

    if photo and (not accepted_light(folder, plan, shot) or plan.production.background != "photo"):
        raise StudioError("空景缺少有效复核记录。")
    if treatment and treatment.composition and shot.text:
        from app.infrastructure.rendering.advert import compose_ad

        return compose_ad(
            folder, plan, shot, original, subject, frame, treatment, features, photo=photo
        )

    issue = plan.production.repairs.get(shot.kind) if studio else ""
    if photo:
        bg = photo_stage(folder, plan, frame)
    else:
        bg = illuminate(backdrop(folder, plan, shot, frame), frame)
        if (
            studio
            and variant == 2
            and not plan.production.unified
            and plan.production.mood != "quiet"
        ):
            bg = printed_stage(bg, frame)
    if treatment:
        substrate(bg, treatment, frame, photo)
    fusion = None
    if treatment and plan.production.edition >= 7:
        from app.infrastructure.composition.fusion import grounded, setup, support

        fusion, with_board = setup(bg, plan, shot, frame, treatment, variant)
    if issue in ("weak_type", "crowded"):
        bg = veil(bg, frame, 0.9)
    draw = ImageDraw.Draw(bg)
    setting = frame.setting
    _, _, ink, accent = COLORS[setting]
    if frame.stage:
        _, _, ink, accent, _ = STAGE_COLORS[frame.stage.palette]
    if issue == "weak_type":
        ink = "#141719"
    story = plan.creative.story
    ratios = []
    layers = []
    takes = plan.production.takes if studio and plan.production.edition >= 8 else []
    ids = [0] if takes else []
    particles = 0
    face = frame.typeface or ("serif" if setting in ("silk", "botanical") else "bold")

    def caption(value, box, **kw):
        if value:
            ratios.append(lettering(bg, value, box, ink, **kw))

    center = frame.anchor == "center"
    right = frame.anchor == "right"
    secondary = shot.kind == Kind.DETAIL or (shot.kind == Kind.FEATURE and frame.focus == "detail")
    prop = story.prop if shot.kind == Kind.SCENE else "none"
    # 旧构图没有器皿前沿遮罩。禁止将局部误解成可分离的完整实物。
    if (
        studio
        and plan.production.edition >= 11
        and prop in ("plate", "boat")
        and not any(t.use == "whole" for t in takes)
    ):
        prop = "none"
    if fusion and (not plan.production.props or shot.kind in plan.production.omit_props):
        prop = "none"
    if frame.scale:
        region, title, subtitle, cx = regions(
            frame,
            shot.text,
            subject,
            inset=secondary
            or prop in ("plate", "boat")
            or shot.kind == Kind.FEATURE
            or bool(plan.campaign),
            variant=variant,
        )
    elif center:
        region = (68, 374 if shot.text else 76, 1532, 1480)
        title = (300, 73, 1300, 226) if setting == "botanical" else (110, 61, 1490, 226)
        subtitle = (160, 262, 1440, 333)
        cx = 800
    else:
        cx = 394 if right else 1206
        x = 72 if right else 892
        box = (757, 1545) if right else (55, 843)
        region = (box[0], 95, box[1], 1465)
        top = 157 if secondary or prop in ("plate", "boat") else (282 if variant else 231)
        title = (x, top, x + 636, top + 343)
        subtitle = (x, top + 391, x + 636, top + 484)
    if studio and shot.text:
        if features is not None:
            features["quiet"] = quietness(bg, title)
        if not center and variant == 0 and not treatment:
            a, top, r, b = title
            if shot.kind == Kind.FEATURE and len(shot.text.headline) == 4:
                title = (a, top, r, top + 501)
                subtitle = (a, top + 546, r, top + 637)
            elif shot.kind == Kind.SCENE:
                title = (a, top + 28, r, min(641, b + 62))
                subtitle = (a, title[3] + 40, r, title[3] + 128)
    if not center and not treatment:
        x, top = title[:2]
        if shot.text:
            if (frame.stage and frame.stage.pattern in ("rays", "folds")) or (
                studio and setting == "comic"
            ):
                for i in range(3):
                    draw.polygon(
                        [
                            (x + 50 + i * 16, top - 23),
                            (x + 2 + i * 59, top - 72),
                            (x + 26 + i * 57, top - 82),
                        ],
                        fill=accent,
                    )
            elif setting == "prism":
                for i in range(3):
                    draw.line((x + i * 39, top - 33, x + 20 + i * 39, top - 69), accent, 12)
            elif setting in ("silk", "botanical"):
                glint(draw, x + 56, top - 67, 37, accent)
            else:
                stroke_arc(draw, x + 8, top - 37, 180, accent)
    if treatment and shot.text:
        ratios.extend(
            draw_type(bg, plan, shot, frame, treatment, title, subtitle, ink, accent, features)
        )
    elif shot.text:
        caption(
            shot.text.headline,
            title,
            face=face,
            weight=(0.024 if studio and face == "bold" else 0.011) if setting != "silk" else 0,
            square=studio and variant == 0 and shot.kind == Kind.FEATURE and not center,
            features=features,
            left=not center,
            angle=3
            if (frame.stage.pattern == "rays" if frame.stage else setting == "comic")
            else 0,
        )
        if (
            studio
            and variant == 0
            and not center
            and shot.text.subtitle
            and len(shot.text.subtitle) <= 11
        ):
            a, t, r, b = subtitle
            w = min(r - a, 106 + len(shot.text.subtitle) * 68)
            draw.rounded_rectangle((a, t, a + w, b), radius=(b - t) // 2, fill=ink)
            ratios.append(
                lettering(bg, shot.text.subtitle, (a + 32, t + 15, a + w - 32, b - 15), "#fffaf0")
            )
        else:
            caption(shot.text.subtitle, subtitle, left=not center)
    if (
        not frame.scale
        and plan.references
        and plan.references.art
        and shot.kind in (Kind.SCENE, Kind.FEATURE)
    ):
        x, y, r, b = region
        height = plan.references.art.advice.height
        region = (x, y + round((b - y) * (96 - height) / 155), r, b)
    display = subject
    if treatment and treatment.frame == "print" and treatment.accent == "rays":
        # 仅旋转整个包装，使用扩展画布保留四角。局部窗口仍从未旋转的底图取样。
        display = subject.rotate(
            3 if frame.anchor == "left" else -3, expand=True, resample=Image.Resampling.BICUBIC
        )
    bounds = pack_position(display, region)
    x, y, r, b = bounds
    if not center and y > 390:
        # 横图侧排时垂直居中，避免将主体挤到画面下角。
        offset = (y - 114) // 2
        bounds = (x, y - offset, r, b - offset)
    if prop == "plinth":
        pedestal(bg, bounds, frame)
        if fusion:
            fusion.props.append("展台")
    if fusion:
        if plan.production.edition >= 8 and variant == 2 and with_board and b >= 1240:
            from app.infrastructure.composition.turntable import stage_product

            bounds = pack_position(display, (x, y, r, min(b, 1392)))
            fusion.surface = "stone"
            obj, pack = stage_product(bg, display, bounds, fusion, accent)
        else:
            if with_board:
                bounds = support(bg, bounds, display, fusion)
            obj, pack = grounded(bg, display, bounds, fusion)
    else:
        obj, pack = product(bg, display, bounds, True)
    if prop in ("plate", "boat"):
        layers = serve(bg, folder, plan, original, cx, prop)
        ids.extend(i for i, take in enumerate(takes) if take.use == "whole")
        if fusion:
            fusion.props.append("餐盘" if prop == "plate" else "纸托")
        particles = len(layers)
    elif secondary and not center:
        tile, particles = inset(folder, plan, original, subject)
        ids.extend(
            i
            for i, take in enumerate(takes)
            if take.use == "macro"
            and (take.source == "detail" or (particles and take.source == "cutout"))
        )
        parts = [p for p in plan.source.instances if p.status == "detail"]
        if particles and len(parts) == 2:
            centers = [(cx - 104, 923, 162), (cx + 104, 1314, 162)]
            size = 325
            if treatment and treatment.frame == "medallion":
                centers = [(cx - 111, 887, 183), (cx + 111, 1266, 183)]
                size = 366
                detail_trim(bg, cx, centers, accent)
            for part, (ox, oy, _) in zip(parts, centers, strict=True):
                layers.append(lens(bg, verified_tile(original, part), ox, oy, size, accent))
            particles = 2
        else:
            layers.append(lens(bg, tile, cx, 1070, 516 if variant else 548, accent))
    elif not center and shot.kind == Kind.FEATURE and not plan.source.food:
        # 横向细节窗取本品原始区域，与最后一张的圆形局部特写区分。
        # 卖点展示优先寻找上半部的结构，保留标签和上下文，避免与圆窗反复使用同一裁片。
        width, height = subject.size
        side = min(width, round(height * 0.52))
        height = min(height, max(1, round(side * 360 / 548)))

        def region_at(fraction):
            left = round((width - side) * fraction)
            top = round((subject.height - height) * 0.13)
            return subject.crop((left, top, left + side, top + height))

        tile = max(
            (region_at(f) for f in (0.5, 0.95, 0.05)),
            key=lambda t: np.asarray(t.getchannel("A").resize((32, 32))).mean(),
        )
        if np.asarray(tile.getchannel("A").resize((32, 32))).mean() < 72:
            tile, _ = inset(folder, plan, original, subject)
        patch = ImageOps.fit(tile, (548, 360), method=Image.Resampling.LANCZOS)
        draw.rounded_rectangle(
            (cx - 294, 930, cx + 294, 1330), 24, fill="#fffdf7", outline=accent, width=3
        )
        for i in range(3):
            draw.line((cx - 98 + i * 74, 1370, cx - 50 + i * 74, 1370), accent, 4)
        layers.append(paste_checked(bg, patch, (cx - 274, 950, cx + 274, 1310)))
    elif (
        plan.campaign
        and shot.kind == Kind.FEATURE
        and not center
        and (studio or frame.anchor == "left")
    ):
        layers.append(printed_photo(bg, subject, cx if studio else 1234))
    elif (
        not center
        and plan.campaign
        and shot.kind == Kind.SCENE
        and any(p.status == "detail" for p in plan.source.instances)
    ):
        tile, particles = inset(folder, plan, original, subject)
        if takes:
            options = [i for i, t in enumerate(takes) if t.use == "macro"]
            if options:
                ids.append(
                    options[0]
                    if not particles
                    else max(options, key=lambda i: takes[i].box[2] - takes[i].box[0])
                )
        if studio and particles:
            # 以已校验颗粒定位，显示更宽的包装实拍上下文，避免把残缺颗粒放大成模糊圆球。
            part = max(
                (p for p in plan.source.instances if p.status == "detail"),
                key=lambda p: p.box[2] - p.box[0],
            )
            verified_tile(original, part)
            x0, y0, x1, y1 = plan.source.package
            x, y, r, b = part.box
            size = min(x1 - x0, y1 - y0, round(1.03 * max(r - x, b - y)))
            u = min(x1 - size, max(x0, (x + r - size) // 2))
            v = min(y1 - size, max(y0, (y + b - size) // 2))
            tile = original.crop((u, v, u + size, v + size))
            particles = 1
        if treatment and treatment.frame == "oval" and studio and particles:
            height = min(y1 - y0, round((b - y) * 1.16))
            width = min(x1 - x0, 2 * height)
            u = min(x1 - width, max(x0, (x + r - width) // 2))
            v = min(y1 - height, max(y0, (y + b - height) // 2))
            layers.append(cameo(bg, original.crop((u, v, u + width, v + height)), cx, 1138, accent))
        else:
            layers.append(lens(bg, tile, cx, 1138, 466 if studio else 480, accent))
    pixels = verify_layers(bg, [pack, *layers])
    check = LayoutCheck(
        take_ids=ids,
        fusion=fusion,
        bounds=bounds,
        coverage=round(sum(obj.getchannel("A").histogram()[128:]) / SIZE**2, 5),
        long_edge=max(obj.size) / SIZE,
        attempts=1,
        contrast=min(ratios, default=None),
        source_match=True,
        checked_pixels=pixels,
        particles=particles,
        crop=secondary,
    )
    return bg, check


def evaluate(image, check, frame, variant, preferred):
    # 在相同的预览尺度下比较重心、边缘密度、可读性及主体大小。没有额外模型调用。
    preview = np.asarray(image.convert("L").resize((144, 144)), dtype=np.float32)
    gy, gx = np.gradient(preview)
    edges = np.minimum(np.hypot(gy, gx), 60)
    y, x = np.indices(edges.shape)
    mass = max(1, edges.sum())
    distance = np.hypot((x * edges).sum() / mass - 71.5, (y * edges).sum() / mass - 71.5)
    occupied = (edges.reshape(9, 16, 9, 16).mean(axis=(1, 3)) > 3.2).mean()
    metrics = {
        "balance": max(0, 1 - distance / 64),
        "distribution": max(0, 1 - abs(occupied - 0.68)),
        "contrast": min((check.contrast or 10) / 10, 1),
        "definition": min(1, float(np.percentile(edges, 95)) / 36),
        "prominence": 0.6 * min(1, check.long_edge / 0.86) + 0.4 * min(1, check.coverage / 0.31),
        "direction": float(frame.anchor == preferred.anchor),
    }
    weights = {
        "balance": 22,
        "distribution": 19,
        "contrast": 14,
        "definition": 12,
        "prominence": 25,
        "direction": 8,
    }
    return Candidate(
        setting=frame.setting,
        stage=frame.stage,
        anchor=frame.anchor,
        variant=variant,
        score=round(sum(weights[k] * v for k, v in metrics.items()), 2),
        metrics={k: round(v, 3) for k, v in metrics.items()},
    )


def select_layout(folder, plan, shot, original, *, judge=None):
    verify_cutout(plan, original)
    subject = original.crop(plan.source.package)
    box = subject.getchannel("A").getbbox()
    if not box:
        raise StudioError("未检测到有效商品主体。")
    from app.infrastructure.rendering.resolution import enhance_display

    subject = enhance_display(plan, subject.crop(box))
    kind = shot.kind
    direction = plan.creative
    if plan.production:
        from app.infrastructure.rendering.studio import select_concept

        return select_concept(folder, plan, shot, original, subject, editorial, evaluate, judge)
    preferred = getattr(direction.story, kind)
    standard = {
        Kind.SCENE: ("sunlit", "right"),
        Kind.FEATURE: ("comic", "left"),
        Kind.DETAIL: ("botanical", "left"),
    }
    classic = plan.campaign == "snack" and (preferred.setting, preferred.anchor) == standard[kind]
    alternate = preferred.model_copy()
    if direction.evidence or preferred.stage:
        classic = False
    elif not classic:
        alternate.anchor = {"left": "right", "right": "left", "center": "right"}[preferred.anchor]
    if preferred.anchor == "center" and kind == Kind.FEATURE:
        alternate.anchor = "left"
    # 改字时保留已选构图，不切换主体位置。
    history = direction.options.get(kind)
    options = []
    best = None
    for i, frame in enumerate((preferred, alternate)):
        if history and i != history[0].variant:
            continue
        try:
            if classic and not i:
                canvas = compose_campaign(folder, plan, shot, original, subject)
                check = plan.checks[kind]
            else:
                canvas, check = editorial(folder, plan, shot, original, subject, frame, i)
        except UnsafeLayout:
            if history or (i and not best):
                raise
            continue
        row = evaluate(canvas, check, frame, i, preferred)
        row.sampled_light = bool(accepted_light(folder, plan, shot))
        if best is None or row.score > best[0].score:
            if best:
                best[1].close()
            best = (row, canvas, check)
        else:
            canvas.close()
        options.append(row)
    if not history:
        direction.options[kind] = sorted(options, key=lambda row: -row.score)
    plan.checks[kind] = best[2]
    return best[1]
