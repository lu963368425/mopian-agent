"""场景与印刷介质只作用在底板上，原包装、取景和文字单独合成。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.infrastructure.lighting.studio_light import studio_light
from app.infrastructure.rendering.campaign import lettering, stroke_arc
from app.infrastructure.rendering.commercial import burst, position, split_at
from app.infrastructure.rendering.poster_paper import botanical, comic, paper
from app.infrastructure.rendering.studio import photo_stage, quietness
from app.infrastructure.rendering.typography import choose


def develop(folder, plan, frame, c, photo, decorate, swatch):
    deep, mid, cream, gold = swatch
    left = frame.anchor == "left"
    v, u = np.mgrid[0:1:440j, 0:1:440j].astype("f")
    if c.layout == "daylight":
        if plan.production.shoot:
            from app.infrastructure.composition.photography import expose

            bg = expose(folder, plan, frame, c, photo, swatch)
            if decorate and c.scenery in ("arcade", "morning"):
                from app.infrastructure.rendering.sets import sunroom

                bg = sunroom(bg, plan.production.shoot, c, swatch)
                if plan.production.edition >= 12 and c.tray and not photo:
                    from app.infrastructure.rendering.sets import window_light

                    window_light(bg, plan.production.shoot, c, swatch)
            return bg
        bg = photo_stage(folder, plan, frame) if photo else studio_light(plan.brief.style, None)
        # 在对焦平面上方逐步柔化远景。按主商品位置给实物后方留下暖色轮廓光。
        cx = (c.product[0] + c.product[2]) / 3200
        horizon = frame.stage.horizon / 100 if frame.stage else 0.78
        blur = np.clip((horizon - v) * 1.38, 0, 0.92)
        fog = Image.fromarray(np.uint8(255 * blur)).resize(bg.size)
        bg.paste(bg.filter(ImageFilter.GaussianBlur(12)), (0, 0), fog)
        distance = np.hypot(u - cx, (v - 0.45) * 0.79)
        position(bg, np.clip(0.31 - distance * 0.58, 0, 0.31), "#fff6da")
        axis = (1 - u if left else u) - v * 0.78
        shafts = 0.34 * np.exp(-(((axis - 0.08) / 0.155) ** 2)) + 0.25 * np.exp(
            -(((axis + 0.16) / 0.042) ** 2)
        )
        position(bg, shafts * (1 - v) ** 2, "#fffdf3")
        fade = np.clip((np.hypot(u - 0.5, v - 0.45) - 0.41) * 0.36, 0, 0.12)
        position(bg, fade, deep)
        return paper(bg, 1.95)
    if c.free and (c.layout == "broadside" or c.layout == "editorial" and decorate):
        from app.infrastructure.composition.photography import print_field
        from app.infrastructure.rendering.sets import folio, poster_finish

        if c.scenery == "folio":
            return folio(c, swatch)
        bg = print_field(c, frame, swatch)
        return poster_finish(bg, c, swatch) if c.scenery == "festival" else bg
    if c.layout == "broadside":
        if c.palette == "citrus":
            bg = comic()
        else:
            bg = ImageOps.colorize(Image.linear_gradient("L"), cream, gold).resize((1600, 1600))
            d = ImageDraw.Draw(bg)
            d.polygon([(0, 1180), (1600, 817), (1600, 1600), (0, 1600)], deep)
            bg = paper(bg, 5)
        if not left:
            bg = ImageOps.mirror(bg)
        # 标题区与斜切色带错开；长卖点文案需要更高的亮区。
        cap = c.caption
        if cap[3] > 783:
            position(
                bg,
                np.clip((cap[3] + 53 - v * 1600) / 55, 0, 1) * np.clip((v - 0.34) * 2, 0, 0.93),
                cream,
            )
        return bg
    if c.layout == "herbarium" and decorate:
        bg = botanical()
        return bg if left else ImageOps.mirror(bg)
    bg = Image.new("RGB", (1600, 1600), cream)
    position(bg, 0.24 * (u * v + 0.12), mid)
    d = ImageDraw.Draw(bg)
    d.ellipse((-570, 1415, 2140, 1940), mid)
    for shift in (0, 12):
        d.arc((-550, 1406 - shift, 2180, 1925), 185, 355, gold, 3)
    return paper(bg, 3)


def typeset(bg, shot, c, art, features, swatch):
    deep, mid, cream, _ = swatch
    feature = c.layout == "broadside"
    detail = c.layout in ("herbarium", "editorial")
    ink = deep if c.layout != "daylight" else "#351907"
    if c.palette == "citrus" and feature:
        ink = "#042e2b"
    draw = ImageDraw.Draw(bg)
    word = shot.text.headline
    head, name = choose(art.face, word)
    features["font_name"] = name
    features["quiet"] = quietness(bg, c.heading)
    x, y, r, b = c.heading
    if feature:
        if y > 100:
            burst(draw, x + int((r - x) * 0.26), y - 7, min(94, y - 10), "#ed8015")
        stroke_arc(draw, x + 38, b + 50, r - x - 85, "#fff6c5", -19)
        stroke_arc(draw, x + 102, b + 55, r - x - 166, "#e7a733", -13)
    if c.free and detail and c.windows and not c.footer:
        stroke_arc(draw, x + (r - x) // 5, b + 27, (r - x) * 3 // 5, mid, -12)
    if detail and c.footer:
        stroke_arc(draw, x + int((r - x) * 0.46), b + 35, int((r - x) * 0.45), "#8cb073", 10)
    tilt = (-4 if c.free and c.angle < 0 else 4) if feature and c.flow == "diagonal" else 0
    cut = split_at(word) if c.lines == 2 or len(word) > 10 else 0
    if cut and features.get("editorial"):
        from app.infrastructure.rendering.editorial import line_break

        cut = line_break(word)
    if not cut and c.lines == 2 and len(word) == 4:
        cut = 2
    ratios = [
        lettering(
            bg,
            word,
            c.heading,
            ink,
            typeface=head,
            features=features,
            angle=tilt,
            weight=0.014 if art.face == "brush" else 0.004,
            cut_at=cut,
        )
    ]
    if shot.text.subtitle:
        x, y, r, b = c.caption
        if c.footer:
            for pad, color, line in ((42, deep, 4), (34, mid, 3)):
                draw.rounded_rectangle(
                    (x - pad, y - 23 - pad // 3, r + pad, b + 23 + pad // 3),
                    radius=74,
                    fill=cream,
                    outline=color,
                    width=line,
                )
        body, _ = choose(
            "brush" if c.footer and c.layout == "herbarium" else "book", shot.text.subtitle
        )
        if c.free and feature and x + 80 < r and c.scenery != "festival":
            draw.rounded_rectangle((x - 7, y - 7, r + 7, b + 7), radius=(b - y) // 2 + 6, fill=ink)
            ink = cream
            x, r = x + 30, r - 30
            y, b = y + 15, b - 15
        sub_features = {}
        subcut = 0 if len(shot.text.subtitle) <= 15 else split_at(shot.text.subtitle)
        if features.get("editorial"):
            from app.infrastructure.rendering.editorial import line_break

            subcut = (
                line_break(shot.text.subtitle)
                if b - y >= 82 and (r - x) < 39 * len(shot.text.subtitle)
                else 0
            )
            max_height = max(
                1, int(features.get("title_height", 140) * (0.54 if not subcut else 1.08))
            )
            if b - y > max_height:
                y += (b - y - max_height) // 2
                b = y + max_height
        ratios.append(
            lettering(
                bg,
                shot.text.subtitle,
                (x, y, r, b),
                ink,
                typeface=body,
                angle=tilt // 2,
                cut_at=subcut,
                features=sub_features,
            )
        )
        if features.get("editorial"):
            features["caption_height"] = sub_features["title_height"]
    return ratios
