"""广告场景的分层绘制。标题、实拍与三维承托面分别校验。"""

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageOps

from app.application.product.takes import open_take
from app.domain.design.art import LayoutCheck
from app.domain.design.models import SIZE, Kind, StudioError
from app.infrastructure.composition.fusion import grounded, sample
from app.infrastructure.composition.turntable import stage_product
from app.infrastructure.rendering.campaign import glint, lettering, pack_position, stroke_arc
from app.infrastructure.rendering.commercial import burst, split_at
from app.infrastructure.rendering.layout import UnsafeLayout, paste_checked, verify_layers
from app.infrastructure.rendering.poster_paper import blossom, branch, paper
from app.infrastructure.rendering.studio import quietness
from app.infrastructure.rendering.typography import choose

# 深色、过渡色、亮纸、金属装饰
SWATCHES = {
    "citrus": ("#053833", "#168578", "#fff4cc", "#ffb32a"),
    "amber": ("#532118", "#d44716", "#fff2d0", "#ffb42e"),
    "jade": ("#123c2b", "#609761", "#fffbe8", "#dfb95a"),
    "cobalt": ("#081745", "#3458b2", "#f4faff", "#7cdafb"),
    "oat": ("#492d21", "#b37345", "#fff8e9", "#d59349"),
    "lagoon": ("#10344b", "#28969e", "#f0ffff", "#6bdac7"),
    "rose": ("#611729", "#cf425a", "#fff3e2", "#ffa77a"),
}


def background(c, decorate):
    deep, mid, cream, gold = SWATCHES[c.palette]
    x, _, r, _ = c.product
    cx = (x + r) // 2
    v, u = np.mgrid[0:1:500j, 0:1:500j].astype("f")
    radius = np.hypot((u - cx / SIZE) * 0.92, v - 0.445)
    slope = 1 if cx < 800 else -1
    poster = c.layout in ("marquee", "concert")
    level = np.clip(0.66 - radius, 0, 1)
    if poster:
        # 暗场和聚光光束。色阶保留给标题及包装白标。
        intensity = (level**1.7 * 1.55 + 0.06 * np.sin((u + 0.27 * v) * 17)).clip(0.0, 1)
        low, high = deep, mid
    else:
        intensity = np.clip((0.16 + u * 0.25) * v + 0.028 * np.cos((u + 0.4 * v) * 11), 0, 0.38)
        low, high = cream, mid
    a = np.array(ImageColor.getrgb(low))
    z = np.array(ImageColor.getrgb(high))
    image = Image.fromarray(np.uint8(a + (z - a) * intensity[:, :, None])).resize((SIZE, SIZE))
    d = ImageDraw.Draw(image)
    if poster:
        ring = round((r - x) * 0.45 + 95)
        if c.layout == "concert":
            ring = 644
        center = 813
        if c.layout == "marquee":
            # 同心弧从包装身后穿过，右侧避开文案。
            ring = min(ring, (r - x) // 2 + 35)
            for i in range(4):
                rad = ring + i * 15
                d.ellipse(
                    (cx - rad, center - rad, cx + rad, center + rad),
                    fill=gold if not i else None,
                    outline=cream if not i else mid,
                    width=6 if not i else 3,
                )
        else:
            for i in range(5):
                rad = ring - i * 35
                d.rounded_rectangle(
                    (cx - rad, 495 + i * 31, cx + rad, 1935),
                    radius=rad,
                    outline=gold if not i else mid,
                    width=5,
                )
        # 弧形的纸面舞台
        d.ellipse((-1100, 1252, 2700, 1942), fill=mid, outline=gold, width=4)
        d.ellipse((-1125, 1287, 2730, 2094), fill=deep)
        for sx in (86, 1514):
            for sy, sz in ((90, 22), (1189, 17), (1319, 10)):
                if c.layout != "concert" or sy > 200:
                    glint(d, sx, sy, sz, gold)
    elif c.layout == "cover":
        d.ellipse((cx - 614, 10, cx + 614, 1670), fill=gold)
        d.polygon(
            [(0, 1286 + slope * 104), (1600, 1286 - slope * 104), (1600, 1600), (0, 1600)], deep
        )
    else:
        # 取景一侧有安静的浅底，承托一侧做高低错层。
        if c.layout == "diptych":
            rad = (r - x) // 2 + 66
            d.rounded_rectangle(
                (cx - rad, 54, cx + rad, 1860), radius=rad, fill=mid, outline=gold, width=7
            )
            d.rounded_rectangle(
                (cx - rad + 22, 76, cx + rad - 22, 1838), radius=rad - 22, outline=cream, width=3
            )
        if c.layout == "gallery":
            for i in range(6):
                rad = 510 + i * 28
                d.arc((cx - rad, 774 - rad, cx + rad, 774 + rad), 0, 360, fill=gold, width=3)
        if c.heading[1] < 1000:
            d.ellipse((-580, 1305, 2190, 2034), fill=deep, outline=gold, width=6)
        if decorate and c.palette == "jade":
            anchor = 0 if cx < 800 else 1600
            sign = 1 if anchor == 0 else -1
            if c.layout != "panorama":
                branch(image, (anchor, 0), (anchor + sign * 287, 78), 0.4)
                blossom(image, anchor + sign * 100, 74, 90)
            branch(image, (1600 - anchor, 1594), (1600 - anchor - sign * 424, 1467), 0.36)
            blossom(image, 1600 - anchor - sign * 93, 1486, 106)
            blossom(image, 1600 - anchor - sign * 200, 1546, 59)
    return paper(image, 3.2)


def type_layer(bg, shot, art, features):
    c = art.composition
    deep, _, cream, gold = SWATCHES[c.palette]
    dark = c.layout in ("marquee", "concert")
    ink = cream if dark else deep
    d = ImageDraw.Draw(bg)
    word = shot.text.headline
    head, name = choose(art.face, word)
    body, _ = choose("book", shot.text.subtitle)
    x, y, r, b = c.heading
    features["font_name"] = name
    features["quiet"] = quietness(bg, c.heading)
    values = []
    if c.layout == "marquee":
        burst(d, x + 104, y - 89, 105, gold)
        stroke_arc(d, x + 35, b + 75, r - x - 60, gold, -25)
    if c.layout in ("diptych", "gallery"):
        stroke_arc(d, x + 38, b + 18, (r - x) // 2, gold, 0)
        glint(d, r - 39, b + 12, 25, deep)
    sep = split_at(word) if (b - y) / (r - x) > 0.41 or len(word) > 11 else 0
    values.append(
        lettering(
            bg,
            word,
            c.heading,
            ink,
            typeface=head,
            features=features,
            cut_at=sep,
            angle=4 if c.layout == "marquee" else 0,
            weight=0.008 if art.face == "brush" else 0,
        )
    )
    if shot.text.subtitle:
        x, y, r, b = c.caption
        is_band = c.layout in ("marquee", "concert", "cover")
        if is_band:
            fill = gold if dark else deep
            d.rounded_rectangle((x - 21, y - 23, r + 21, b + 23), radius=75, fill=fill)
            caption_ink = deep if dark else cream
        else:
            caption_ink = deep
        values.append(
            lettering(
                bg,
                shot.text.subtitle,
                c.caption,
                caption_ink,
                typeface=body,
                cut_at=0 if len(shot.text.subtitle) < 15 else split_at(shot.text.subtitle),
            )
        )
    return values


def photo_window(bg, tile, box, c, *, editorial=False):
    # 窗口只有裁切、缩放与遮罩，禁止把被遮挡的食品补成整粒。
    x, y, r, b = box
    w, h = r - x, b - y
    if not editorial and c.layout == "broadside" and c.flow == "diagonal":
        content = ImageOps.contain(
            tile,
            (min(w, round(tile.width * 2)), min(h, round(tile.height * 2))),
            Image.Resampling.LANCZOS,
        )
        if min(content.size) < 130 or (np.asarray(content.getchannel("A")) > 128).mean() < 0.35:
            raise UnsafeLayout("取景分辨率不足。")
        sheet = Image.new("RGBA", (content.width + 40, content.height + 49), "#fff9e9")
        sheet.alpha_composite(content, (20, 19))
        photo = sheet.rotate(
            -6 if c.angle > 0 else 6, expand=True, resample=Image.Resampling.BICUBIC
        )
        photo.thumbnail((w + 32, h), Image.Resampling.LANCZOS)
        l, t = (x + r - photo.width) // 2, (y + b - photo.height) // 2
        shade = Image.new("L", bg.size)
        shade.paste(photo.getchannel("A").point(lambda v: v * 0.53), (l + 14, t + 23))
        bg.paste("#092125", (0, 0), shade.filter(ImageFilter.GaussianBlur(14)))
        return paste_checked(bg, photo, (l, t, l + photo.width, t + photo.height))
    # 对于较小实拍限制放大倍率，保留拍摄时可见的纹理。
    scale = min(1, 2.85 * tile.width / w, 2.85 * tile.height / h)
    if scale < 0.33:
        raise UnsafeLayout("细节图像素不足。")
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = x + (w - tw) // 2, y + (h - th) // 2
    r, b = x + tw, y + th
    patch = ImageOps.fit(tile, (tw, th), method=Image.Resampling.LANCZOS)
    deep, mid, cream, gold = SWATCHES[c.palette]
    arch = c.layout == "gallery"
    rounding = (
        min(tw, th) // 2
        if arch or c.layout in ("panorama", "daylight", "herbarium")
        else min(62, tw // 5)
    )

    if editorial:
        arch = False
        rounding = 18 if c.flow != "orbit" else min(tw, th) // 2

    def outline(d, pad, fill):
        rect = (x - pad, y - pad, r + pad, b + pad)
        d.rounded_rectangle(rect, rounding + pad, fill=fill)
        if arch:
            d.rectangle((x - pad, y + th // 2, r + pad, b + pad), fill=fill)

    mask = Image.new("L", bg.size)
    outline(ImageDraw.Draw(mask), 22, 95)
    bg.paste(
        deep,
        (7, 10) if c.free else (9, 16),
        mask.filter(ImageFilter.GaussianBlur(11 if c.free else 16)),
    )
    d = ImageDraw.Draw(bg)
    for pad, ink in ((7, cream),) if editorial else ((24, mid), (20, cream), (9, gold), (5, cream)):
        outline(d, pad, ink)
    aperture = Image.new("L", bg.size)
    outline(ImageDraw.Draw(aperture), 0, 255)
    alpha = np.minimum(np.asarray(patch.getchannel("A")), np.asarray(aperture.crop((x, y, r, b))))
    if (alpha > 128).mean() < 0.15:
        raise UnsafeLayout("特写有效区域不足。")
    patch.putalpha(Image.fromarray(alpha))
    return paste_checked(bg, patch, (x, y, r, b))


def view_window(bg, tile, box, swatch, label):
    """保留视角照片四边，不用圆窗或铺满裁切。"""
    x, y, r, b = box
    w, h = r - x, b - y
    deep, _, cream, _ = swatch
    photo = ImageOps.contain(tile, (w - 22, h - 72), Image.Resampling.LANCZOS)
    if min(photo.size) < 72 or photo.width > tile.width * 2:
        raise UnsafeLayout("视角实拍的可见区域太小。")
    draw = ImageDraw.Draw(bg)
    draw.rounded_rectangle(
        (x - 8, y - 8, r + 8, b + 8), radius=21, fill="#ffffff", outline=deep, width=3
    )
    draw.rounded_rectangle((x + w // 2 - 60, b - 47, x + w // 2 + 60, b - 5), radius=22, fill=deep)
    lettering(bg, label, (x + w // 2 - 49, b - 42, x + w // 2 + 49, b - 10), cream)
    l, t = x + (w - photo.width) // 2, y + (h - 52 - photo.height) // 2
    return paste_checked(bg, photo, (l, t, l + photo.width, t + photo.height))


def compose_ad(folder, plan, shot, original, subject, frame, art, features, *, photo=False):
    from app.infrastructure.composition.plating import plate
    from app.infrastructure.lighting.campaign_light import develop, typeset

    c = art.composition
    p = plan.production
    decorate = p.props and shot.kind not in p.omit_props
    from app.infrastructure.rendering.editorial import print_copy, surface

    swatch = SWATCHES[c.palette]
    editorial = art.finish != "classic"
    from app.infrastructure.rendering.vault import vault

    bg = (
        vault(plan, shot.kind, c, swatch, decorate)
        if art.finish == "vault" and not photo
        else surface(art, swatch, decorate)
        if editorial and not photo
        else develop(folder, plan, frame, c, photo, decorate, swatch)
        if c.flow
        else background(c, decorate)
    )
    report = sample(bg, frame)
    if p.shoot and c.layout == "daylight":
        report.surface = {"ceramic": "stone", "marble": "stone"}.get(
            p.shoot.surface, p.shoot.surface
        )
        if not photo:
            report.key = p.shoot.key
    if not c.flow:
        report.surface = "stone"
    elif c.layout != "daylight":
        report.surface = "paper"
    if not editorial and decorate and c.palette == "jade" and shot.kind == Kind.DETAIL:
        report.props.append("花叶")
    illumination = None
    if p.edition >= 12 and decorate and c.tray and c.serving != "none":
        from app.infrastructure.lighting.table_light import sample_table

        if p.shoot and (not photo or c.layout != "daylight"):
            report.key = p.shoot.key
        illumination = sample_table(bg, c, report, p.shoot)
    if c.angle:
        subject = subject.rotate(c.angle, expand=True, resample=Image.Resampling.BICUBIC)
        subject = subject.crop(subject.getchannel("A").getbbox())
    bounds = pack_position(subject, c.product)
    if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 2:
        raise UnsafeLayout("主体过窄。")
    if decorate and not c.flow and not editorial:
        color = SWATCHES[c.palette][3 if shot.kind == Kind.FEATURE else 1]
        obj, layer = stage_product(bg, subject, bounds, report, color, c.layout != "gallery")
    else:
        obj, layer = grounded(bg, subject, bounds, report, lighting=illumination)
    layers = [layer]
    plated = []
    if decorate and c.rim_ids:
        from app.infrastructure.composition.rim import rim_preview

        portions, plated = rim_preview(bg, folder, plan, original, c, report, illumination)
        layers.extend(portions)
    elif decorate and c.serving != "none" and c.tray:
        portions, plated = plate(bg, folder, plan, original, c, report, illumination)
        layers.extend(portions)
    for i, box in zip(c.indices, c.windows, strict=True):
        if not 0 < i < len(p.takes) or p.takes[i].use not in ("macro", "print", "view"):
            raise StudioError("该素材不能用于特写窗口。")
        tile = open_take(folder, plan, original, i)
        if c.scenery == "botany" and (ref := p.takes[i].rim):
            # 保留袋内上下文，收紧镜头以减少白底标签、卡通或边封抢占画面。
            x, y, r, b = ref.box
            l, t, u, v = p.takes[i].box
            tile = tile.crop(
                (max(x - l - 4, 0), max(y - t - 4, 0), min(r - l + 4, u - l), min(b - t + 4, v - t))
            )
            if p.edition >= 12:
                from app.application.product.particles import verified_tile
                from app.application.product.serving import rim_source

                rows = [row for row in plan.source.instances if row.box == ref.box]
                if len(rows) != 1 or rim_source(original, rows[0]) != ref:
                    raise StudioError("特写与袋内实拍记录不一致。")
                if rows[0].trimmed:
                    tile = verified_tile(original, rows[0])
        if p.takes[i].use == "view":
            if not c.free or p.takes[i].source not in ("side", "back"):
                raise StudioError("商品视角与用途不符。")
            layers.append(view_window(bg, tile, box, swatch, p.takes[i].label))
        else:
            layers.append(photo_window(bg, tile, box, c, editorial=editorial))
    metadata = features if features is not None else {}
    metadata["editorial"] = p.edition >= 13
    contrasts = (
        print_copy(bg, shot, art, metadata, swatch)
        if editorial
        else typeset(bg, shot, c, art, metadata, swatch)
        if c.flow
        else type_layer(bg, shot, art, metadata)
    )
    pixels = verify_layers(bg, layers)
    return bg, LayoutCheck(
        fusion=report,
        bounds=bounds,
        coverage=round(sum(obj.getchannel("A").histogram()[128:]) / SIZE**2, 5),
        long_edge=max(obj.size) / SIZE,
        attempts=1,
        contrast=min(contrasts),
        source_match=True,
        checked_pixels=pixels,
        crop=bool(c.windows),
        particles=len(plated)
        or (
            sum(p.takes[i].source == "cutout" and p.takes[i].use == "macro" for i in c.indices)
            if any(part.status == "detail" for part in plan.source.instances)
            else 0
        ),
        take_ids=[0, *plated, *c.indices],
    )
