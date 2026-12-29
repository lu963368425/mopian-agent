"""实物来源校验。只允许从本次上传的像素裁切，不从参考图或模型图补充商品。"""

import hashlib
import re

import numpy as np
from PIL import Image, ImageChops

from app.application.evaluation.scene_quality import expected_food, is_food
from app.domain.design.art import ProductSource
from app.domain.design.models import StudioError


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def islands(alpha):
    """只在完整透明隔离带切分，避免把袋内颗粒、商标或反光拆成独立物体。"""
    mask = np.asarray(alpha) > 16
    pending = [(0, 0, alpha.width, alpha.height)]
    result = []
    while pending:
        x, y, r, b = pending.pop()
        m = mask[y:b, x:r]
        cols = np.flatnonzero(m.any(axis=0))
        rows = np.flatnonzero(m.any(axis=1))
        if not len(cols):
            continue
        # 只有完全贯通的透明间隔才允许独立取样。
        for vertical, line in enumerate((cols, rows)):
            gaps = np.flatnonzero(np.diff(line) >= 4)
            if len(gaps):
                split = int(line[gaps[0]] + 2)
                if vertical:
                    pending.extend(((x, y, r, y + split), (x, y + split, r, b)))
                else:
                    pending.extend(((x, y, x + split, b), (x + split, y, r, b)))
                break
        else:
            result.append(
                (
                    int(m.sum()),
                    (
                        x + int(cols[0]),
                        y + int(rows[0]),
                        x + int(cols[-1]) + 1,
                        y + int(rows[-1]) + 1,
                    ),
                )
            )
        if len(result) + len(pending) > 32:
            raise StudioError("底图碎片过多，无法可靠分离包装，请使用单件商品的干净底图。")
    return sorted(result, reverse=True)


def bind_source(
    plan,
    folder,
    upload=None,
    classifier=None,
    request="",
    *,
    segmenter=None,
    provider=None,
    reader=None,
    progress=None,
):
    """在调用生图服务前绑定来源。旧作品只有本地抠图，不补造原图校验记录。"""
    with Image.open(folder / "cutout.png") as src:
        cut = src.convert("RGBA")
    box = plan.profile.source_bounds
    if upload is not None:
        if not box and upload.size == cut.size:
            box = (0, 0, *cut.size)
        if not box or upload.size != plan.profile.original_size:
            raise StudioError("无法核对商品在上传底图中的位置。")
        original = upload.crop(box)
        if (
            original.size != cut.size
            or ImageChops.difference(original.convert("RGB"), cut.convert("RGB")).getbbox()
        ):
            raise StudioError("商品像素与上传底图不一致，已停止合成。")
        if (
            plan.profile.method.startswith("原图透明通道")
            and ImageChops.difference(original.getchannel("A"), cut.getchannel("A")).getbbox()
        ):
            raise StudioError("原图透明轮廓已改变，已停止合成。")
    food = is_food(plan, request)
    alpha = cut.getchannel("A")
    package = alpha.getbbox()
    if not package:
        raise StudioError("未找到清晰的商品主体。")
    proof = ProductSource(
        upload_sha256=digest(upload) if upload is not None else "",
        upload_box=box if upload is not None else None,
        cutout_sha256=digest(cut),
        package=package,
        food=food,
    )
    plan.source = proof
    if not food:
        return
    parts = islands(alpha)
    if not parts:
        raise StudioError("无法分离包装，请提供主体清晰的底图。")
    area, primary = parts[0]
    if len(parts) > 1:
        if parts[1][0] > area * 0.28:
            raise StudioError("底图中有多个同等大小的主体，请提供单件商品包装图。")
        proof.package = primary
    proof.note = "未提取到可独立验证的实拍颗粒，仅展示原包装。"
    shape = expected_food(plan)
    if (
        upload is None
        or not shape
        or not hasattr(classifier, "matches_particle")
        or re.search(
            "只[要展示保留原]*包装|仅[要展示保留原]*包装|无道具|不要散落|不要食物|不[要需添加画展示]*颗粒|空无一物|no food|no props|package only",
            request,
            re.IGNORECASE,
        )
    ):
        return
    for pixels, bounds in parts[1:]:
        if not 0.001 <= pixels / area <= 0.045 or len(proof.particles) >= 3:
            continue
        item = cut.crop(bounds)
        w, h = item.size
        if min(w, h) < 32 or not 0.65 <= w / h <= 1.55 or not 0.56 <= pixels / (w * h) <= 0.91:
            continue
        if max(alpha.crop(bounds).getextrema()) < 250:
            continue
        tile = Image.new("RGB", item.size, "white")
        tile.paste(item, mask=item.getchannel("A"))
        if classifier.matches_particle(tile, shape):
            proof.particles.append(bounds)
    if proof.particles:
        proof.note = "海报仅使用底图中分离出的实拍颗粒。"
    elif len(parts) == 1:
        from app.application.product.particles import identify

        identify(
            cut,
            proof,
            shape,
            segmenter,
            classifier,
            provider,
            reader,
            progress,
            layered=bool(
                plan.production and plan.production.edition >= 12 and plan.production.props
            ),
        )


def verify_cutout(plan, cut):
    if plan.source and digest(cut) != plan.source.cutout_sha256:
        raise StudioError("抠图已改变，无法核实包装和颗粒来源，已停止合成。")
