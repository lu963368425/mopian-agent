"""袋内颗粒的实拍证据、可见区域筛选与可复现取样。"""

import base64
import hashlib
import logging
import zlib

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from app.domain.design.art import Particle
from app.domain.design.models import StudioError

logger = logging.getLogger(__name__)
SUPPORTED = {"彩色裹衣花生", "裹衣花生", "花生仁", "葡萄干", "爆米花"}


def encode_mask(mask):
    bits = np.packbits(np.asarray(mask) > 0).tobytes()
    return base64.b64encode(zlib.compress(bits)).decode("ascii")


def decode_mask(row, size):
    count = size[0] * size[1]
    length = (count + 7) // 8
    try:
        reader = zlib.decompressobj()
        data = reader.decompress(base64.b64decode(row.mask, validate=True), length + 1)
        if len(data) != length or not reader.eof or reader.unused_data:
            raise ValueError
        values = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count)
        return Image.fromarray(values.reshape(size[1], size[0]) * 255)
    except (ValueError, zlib.error):
        raise StudioError("颗粒轮廓无法核实，已停止合成。") from None


def extract(cut, row, *, raw=False):
    """只读本轮源图 RGB，实例掩膜只做减法。局部窗口必须完全落在有效轮廓内。"""
    x, y, r, b = row.box
    if not (0 <= x < r <= cut.width and 0 <= y < b <= cut.height):
        raise StudioError("颗粒坐标超出底图。")
    tile = cut.crop(row.box)
    mask = decode_mask(row, tile.size)
    if not raw and row.status == "detail":
        cx, cy, radius = row.circle or (0, 0, 0)
        rect = (cx - radius, cy - radius, cx + radius + 1, cy + radius + 1)
        if not 0 < radius <= min(cx, cy, tile.width - cx - 1, tile.height - cy - 1):
            raise StudioError("颗粒取景框超出掩膜。")
        tile = tile.crop(rect)
        window = Image.new("L", tile.size)
        ImageDraw.Draw(window).ellipse((0, 0, tile.width - 1, tile.height - 1), fill=255)
        if ImageChops.subtract(window, mask.crop(rect)).getbbox():
            raise StudioError("颗粒取景框超出实拍轮廓。")
        mask = window
    tile.putalpha(ImageChops.multiply(tile.getchannel("A"), mask))
    return tile


def shared_pixels(first, second):
    """外接框允许相交，同一实拍像素不能来自两个入选实例。"""
    (x, y, r, b), alpha = first
    (a, d, c, e), other = second
    x0, y0, x1, y1 = max(x, a), max(y, d), min(r, c), min(b, e)
    if x0 >= x1 or y0 >= y1:
        return False
    left = np.asarray(alpha.crop((x0 - x, y0 - y, x1 - x, y1 - y)))
    right = np.asarray(other.crop((x0 - a, y0 - d, x1 - a, y1 - d)))
    return bool(np.logical_and(left, right).any())


def fingerprint(tile):
    return hashlib.sha256(tile.tobytes()).hexdigest()


def verified_tile(cut, row):
    tile = extract(cut, row)
    if row.status == "reject" or fingerprint(tile) != row.rgb_sha256:
        raise StudioError("颗粒与底图取样记录不符，已停止合成。")
    return tile


def inscribed(mask):
    """在质心附近寻找安全内切圆，远离包装边缘。保留约 3 像素安全带。"""
    yy, xx = np.where(mask)
    dy, dx = np.where(~np.pad(mask, 1))
    cy, cx = round(yy.mean()), round(xx.mean())
    stride = max(2, min(mask.shape) // 20)
    best = (0, 0, 0)
    for y in range(cy - 2 * stride, cy + 2 * stride + 1, stride):
        for x in range(cx - 2 * stride, cx + 2 * stride + 1, stride):
            if not mask[y, x]:
                continue
            radius = int(np.sqrt(((dx - x - 1) ** 2 + (dy - y - 1) ** 2).min())) - 3
            if radius > best[-1]:
                best = (x, y, radius)
    return best


def screen(tile, row):
    rgb = np.asarray(tile)[:, :, :3]
    alpha = np.asarray(tile.getchannel("A"))
    mask = alpha > 248
    if mask.mean() < 0.34 or (alpha > 0).sum() != mask.sum():
        return "轮廓破碎或透明边缘"
    bright = (rgb.min(axis=2) > 230) & mask
    dark = (rgb.max(axis=2) < 80) & mask
    if bright.sum() / mask.sum() > 0.034:
        return "白字或强反光覆盖"
    if dark.sum() / mask.sum() > 0.025:
        return "深色印刷或包装边缘"
    if row.iou < 0.9 or row.stability < 0.93:
        return "分割稳定性不足"
    if not 0.65 <= mask.mean() <= 0.88 or not 0.62 <= tile.width / tile.height <= 1.6:
        return "可见轮廓不完整"
    if np.std(rgb[mask].astype(float).mean(axis=1)) < 12:
        return "表面细节不足"
    return ""


def complete(mask):
    """整粒要求四侧自然收束，不能把被包装截断的直边当作天然外形。"""
    yy, xx = np.where(mask)
    w, h = np.ptp(xx) + 1, np.ptp(yy) + 1
    if not 0.84 <= w / h <= 1.19 or not 0.72 <= mask.sum() / (w * h) <= 0.83:
        return False
    for line, length in ((xx, h), (yy, w)):
        if max((line == line.min()).sum(), (line == line.max()).sum()) > 0.25 * length:
            return False
    y, x = np.indices(mask.shape)
    oval = ((x - xx.mean()) / (w / 2)) ** 2 + ((y - yy.mean()) / (h / 2)) ** 2 <= 1
    return (oval & mask).sum() / (oval | mask).sum() > 0.95


def evaluate(cut, detections, classifier, shape, reader, *, layered=False):
    rows, eligible, images = [], [], []
    for item in detections:
        interior = cut.crop(item.box).getchannel("A").point(lambda v: 255 if v > 248 else 0)
        valid = ImageChops.multiply(item.mask, interior)
        row = Particle(
            box=item.box,
            point=item.point,
            origin=item.origin,
            iou=round(item.iou, 4),
            stability=round(item.stability, 4),
            mask=encode_mask(valid),
        )
        rows.append(row)
        tile = extract(cut, row)
        row.reason = screen(tile, row)
        if row.reason:
            continue
        flat = Image.new("RGB", tile.size, "white")
        flat.paste(tile, mask=tile.getchannel("A"))
        if reader and reader(flat).strip():
            row.reason = "识别到包装文字"
            continue
        eligible.append(row)
        images.append(flat)
    if not eligible:
        return rows
    scores = classifier.particle_scores(images, shape)
    viable = []
    for row, (similarity, margin) in zip(eligible, scores, strict=True):
        row.similarity, row.margin = round(float(similarity), 4), round(float(margin), 4)
        if not (similarity >= 0.24 and margin >= 0.016):
            row.reason = "食品与包装图案区分度不足"
            continue
        tile = extract(cut, row)
        mask = np.asarray(tile.getchannel("A")) > 0
        whole = complete(mask)
        circle = None if whole else inscribed(mask)
        if circle and circle[-1] < 46:
            row.reason = "无遮挡部分过小"
            continue
        color = np.array(tile.convert("RGB"))[mask].mean(axis=0)
        quality = row.iou + row.stability + margin + (1 if whole else circle[-1] / 200)
        viable.append((quality, row, circle, color))
    selected = []
    occupied = []
    for _, row, circle, color in sorted(viable, key=lambda x: -x[0]):
        if len(selected) >= (4 if layered else 2) or any(
            np.linalg.norm(color - other) < 26 for other in selected
        ):
            row.reason = "与优先入选的实例相近或版面已满"
            continue
        if selected and bool(circle) != any(r.status == "detail" for r in rows):
            row.reason = "优先展示完整实拍颗粒"
            continue
        region = (row.box, extract(cut, row, raw=True).getchannel("A"))
        if any(shared_pixels(region, other) for other in occupied):
            row.reason = "与优先入选的实拍区域重叠"
            continue
        occupied.append(region)
        row.status = "detail" if circle else "whole"
        row.reason = "边缘遮挡，仅取内部实拍特写" if circle else "完整轮廓通过质检"
        row.circle = circle
        row.rgb_sha256 = fingerprint(extract(cut, row))
        selected.append(color)
    if layered and len(selected) < 4 and any(row.status == "detail" for row in rows):
        from app.application.product.serving import recover_arcs

        try:
            rows = recover_arcs(cut, rows, classifier, shape, reader)
        except Exception as exc:  # noqa: BLE001 - 二次筛查失败不影响首轮已核验的实物
            logger.warning("局部复筛不可用 %s", type(exc).__name__)
    return rows


def identify(
    cut, proof, shape, segmenter, classifier, provider, reader, progress, *, layered=False
):
    if not segmenter or shape not in SUPPORTED or not segmenter.installed:
        return
    if progress:
        progress(44, "正在定位袋内实物并用 SAM 2 分割、核对颗粒")
    proof.locator = "local"
    if getattr(provider, "can_analyze_art", False) and hasattr(provider, "locate_particles"):
        try:
            proof.vision_points = provider.locate_particles(cut, shape)
            proof.locator = "vision"
            if not proof.vision_points:
                proof.note = "视觉模型未识别到可确认的袋内实物，仅展示原包装。"
                return
        except (StudioError, OSError):
            proof.locator = "fallback"
    try:
        detections = segmenter.segment(cut, proof.vision_points)
        rows = evaluate(cut, detections, classifier, shape, reader, layered=layered)
    except Exception as exc:  # noqa: BLE001 - 可选推理故障只允许保留包装
        logger.warning("袋内实物未通过验证 %s", type(exc).__name__)
        proof.note = "袋内颗粒分割或核验不可用，仅展示原包装。"
        return
    proof.segmentation = "sam2.1-hiera-tiny"
    proof.instances = rows
    proof.particles = [r.box for r in rows if r.status != "reject"]
    n = len(proof.particles)
    if n:
        mode = "局部实拍特写" if any(r.status == "detail" for r in rows) else "完整实拍颗粒"
        proof.note = f"SAM 2 筛选了 {len(rows)} 个候选，海报采用 {n} 处{mode}，未补画。"
    else:
        proof.note = f"SAM 2 筛选了 {len(rows)} 个候选，未通过实物质检，仅展示原包装。"
