"""作品内实拍清单。原片由作品持有，区域只引用已核实的像素。"""

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image

from app.application.product.materials import flat, load_material, material
from app.application.product.particles import verified_tile
from app.application.product.product_source import verify_cutout
from app.domain.design.art import Take
from app.domain.design.models import StudioError


def fingerprint(image):
    tag = f"{image.mode}/{image.width}/{image.height}".encode()
    digest = hashlib.sha256(tag)
    digest.update(image.tobytes())
    return digest.hexdigest()


def measure(tile):
    reduced = np.asarray(flat(tile).convert("L").resize((48, 48)), dtype="f")
    value = np.mean(np.abs(np.diff(reduced, axis=0))) + np.mean(np.abs(np.diff(reduced, axis=1)))
    return round(0.55 * min(1, min(tile.size) / 460) + 0.45 * min(1, value / 29), 3)


def checked_crop(image, box):
    x, y, r, b = box
    if not (0 <= x < r <= image.width and 0 <= y < b <= image.height):
        raise StudioError("实拍区域超出底图边界。")
    return image.crop(box)


def source_pixels(image, proof, box, source, use):
    # 袋内完整颗粒的透明边界必须与摆盘一致，矩形框内可能还有其他食品。
    if source == "cutout" and use == "whole" and (proof.segmentation or proof.instances):
        rows = [p for p in proof.instances if p.status == "whole" and p.box == box]
        if len(rows) != 1 or box not in proof.particles:
            raise StudioError("缺少完整颗粒的实拍记录。")
        return verified_tile(image, rows[0])
    return checked_crop(image, box)


def package_detail(original, box):
    """在包装上搜索适合横向展示的高反差细节，避开透明边缘和大面积白标。"""
    x, y, r, b = box
    if min(r - x, b - y) < 320:
        return None
    image = original.crop(box)
    image.thumbnail((200, 280), Image.Resampling.LANCZOS)
    w, h = image.size
    a = np.asarray(image.getchannel("A"))
    grey = np.asarray(image.convert("L"), dtype="f")
    dy, dx = np.gradient(grey)
    strength = np.minimum(80, np.hypot(dx, dy))
    width = min(round(w * 0.66), round(h * 0.75))
    height = round(width * 0.64)
    best = None
    for top in range(h // 8, h - height - 3, 3):
        for left in range(w // 16, w - width - 2, 3):
            area = np.s_[top : top + height, left : left + width]
            if (a[area] > 240).mean() < 0.94 or (grey[area] > 236).mean() > 0.31:
                continue
            score = (
                strength[area].mean()
                - 0.44 * (strength[area][[0, -1], :].mean() + strength[area][:, [0, -1]].mean()) / 2
            )
            if best is None or score > best[0]:
                best = score, left, top
    if best is None or best[0] < 8:
        return None
    _, u, v = best
    return (
        x + round(u * (r - x) / w),
        y + round(v * (b - y) / h),
        x + round((u + width) * (r - x) / w),
        y + round((v + height) * (b - y) / h),
    )


def inventory(folder, plan):
    with Image.open(folder / "cutout.png") as src:
        original = src.convert("RGBA")
    verify_cutout(plan, original)
    proof = plan.source
    result = []
    previews = []

    def add(image, box, source, label, use="macro", rim=None):
        tile = source_pixels(image, proof, box, source, use)
        fp = fingerprint(tile)
        # 仅比较同用途的近重复素材。色差及轮廓同时保留，避免误删不同颜色。
        small = np.asarray(flat(tile).resize((24, 24)), dtype="f")
        if use == "macro" and any(
            t.use == use and (fp == t.digest or np.abs(small - im).mean() < 3)
            for t, im in zip(result, previews, strict=True)
        ):
            return
        previews.append(small)
        result.append(
            Take(
                source=source,
                use=use,
                box=box,
                digest=fp,
                label=label,
                quality=measure(tile),
                rim=rim,
            )
        )

    add(original, proof.package, "cutout", "商品主体", "pack")
    if extra := material(plan, "detail"):
        photo = load_material(folder, extra)
        add(photo, photo.getchannel("A").getbbox(), "detail", "细节附图")
    if loose := material(plan, "loose"):
        photo = load_material(folder, loose)
        for i, box in enumerate(loose.boxes, 1):
            add(photo, box, "loose", f"散装实拍 {i}", "whole")
    l, t, right, bottom = proof.package
    parts = [p for p in proof.instances if p.status == "detail"]
    if loose is None and proof.particles and not parts:
        for i, box in enumerate(proof.particles, 1):
            add(original, box, "cutout", f"底图实物 {i}", "whole")
    if parts and [p.box for p in parts] != proof.particles:
        raise StudioError("实拍位置与分割记录不一致。")
    for i, part in enumerate(parts, 1):
        from app.application.product.serving import rim_source

        verified_tile(original, part)
        x, y, r, b = part.box
        # 扩展取景范围，保留相邻颗粒和袋内关系。此区域只允许放在实拍窗口内。
        dx, dy = round((r - x) * 0.30), round((b - y) * 0.18)
        add(
            original,
            (max(l, x - dx), max(t, y - dy), min(right, r + dx), min(bottom, b + dy)),
            "cutout",
            f"袋内局部 {i}",
            rim=rim_source(original, part)
            if plan.production
            and plan.production.edition >= 11
            and proof.food
            and proof.segmentation
            and not loose
            else None,
        )
    if not parts:
        # 选有内容的细节区，避开空心商品的透明中心。
        w, h = right - l, bottom - t
        span = min(w, h)
        sw, sh = max(1, round(span * 0.76)), max(1, round(span * 0.62))
        field = np.asarray(original.crop(proof.package).resize((64, 64)).getchannel("A"))
        dx, dy = round(32 * sw / w), round(32 * sh / h)
        x, y = max(
            ((a, b) for b in (32, 19, 45) for a in (32, 19, 45)),
            key=lambda xy: field[
                max(0, xy[1] - dy) : xy[1] + dy + 1, max(0, xy[0] - dx) : xy[0] + dx + 1
            ].mean(),
        )
        u = l + max(0, min(w - sw, round(x * w / 64 - sw / 2)))
        v = t + max(0, min(h - sh, round(y * h / 64 - sh / 2)))
        add(original, (u, v, u + sw, v + sh), "cutout", "底图近景")
    if plan.production and plan.production.edition >= 9 and proof.food and parts and not loose:
        box = package_detail(original, proof.package)
        if box:
            add(original, box, "cutout", "包装图案", "print")
    for role, label in (("side", "侧面实拍"), ("back", "背面实拍")):
        if view := material(plan, role):
            add(load_material(folder, view), view.boxes[0], role, label, "view")
    return result


def open_take(folder, plan, original, index):
    if not 0 <= index < len(plan.production.takes):
        raise StudioError("实拍编号无效。")
    take = plan.production.takes[index]
    if take.source == "cutout":
        image = original
    elif extra := material(plan, take.source):
        if take.source in ("side", "back") and (take.use != "view" or extra.boxes != [take.box]):
            raise StudioError("商品视角与登记的完整取景不符。")
        image = load_material(folder, extra)
    else:
        raise StudioError("同款附图未通过验证。")
    tile = source_pixels(image, plan.source, take.box, take.source, take.use)
    if fingerprint(tile) != take.digest:
        raise StudioError("实拍素材已变更，请重新上传。")
    return tile


def preview(folder, plan, index):
    with Image.open(folder / "cutout.png") as src:
        original = src.convert("RGBA")
    verify_cutout(plan, original)
    tile = open_take(folder, plan, original, index)
    tile.thumbnail((240, 240), Image.Resampling.LANCZOS)
    data = BytesIO()
    flat(tile).save(data, "JPEG", quality=88)
    return data.getvalue()
