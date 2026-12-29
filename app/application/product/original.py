"""仅对用户主动补充的同底高清照片进行核对，不从检索结果替换商品。"""

import numpy as np
from PIL import Image

from app.domain.design.models import StudioError


def rgba_signature(photo, size):
    resized = photo.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    pixels = np.array(resized, dtype=np.float32)
    pixels[:, :, :3] *= pixels[:, :, 3:] / 255
    return pixels


def verify_master(preview, master):
    """要求同构图、同色、同轮廓，且有可测的额外细节。失败发生在排队和计费之前。"""
    rx, ry = master.width / preview.width, master.height / preview.height
    if min(rx, ry) < 1.45 or abs(rx / ry - 1) > 0.012:
        raise StudioError("请补充同一照片、同一裁切且长宽至少约为底图 1.5 倍的原片。")
    factor = min(1, 512 / max(preview.size))
    size = tuple(max(1, round(x * factor)) for x in preview.size)
    a, b = [rgba_signature(p, size) for p in (preview, master)]
    err = np.abs(a - b)
    # 小面积改字、换色、换包装也要检查，避免白底稀释全局误差。
    tiles = [
        piece.mean()
        for row in np.array_split(err, min(12, size[1]))
        for piece in np.array_split(row, min(12, size[0]), axis=1)
    ]
    if (
        err.mean() > 3.4
        or err[:, :, 3].mean() > 1.5
        or max(tiles) > 13
        or (err.max(axis=2) > 42).mean() > 0.003
    ):
        raise StudioError("两张照片的轮廓、颜色或局部不同。请核对原片，或直接将它作为新底图。")
    # 在原始坐标上选取有纹理的区域。先缩放整图会掩盖插值特征，尤其是长边超过 1450 的图。
    w, h = master.size

    def crops():
        for x in (0, max(0, w // 2 - 192), max(0, w - 384)):
            for y in (0, max(0, h // 2 - 192), max(0, h - 384)):
                box = (x, y, min(x + 384, w), min(y + 384, h))
                patch = master.crop(box)
                sample = rgba_signature(patch, patch.size)
                gx = np.mean(np.abs(np.diff(sample, axis=1)))
                gy = np.mean(np.abs(np.diff(sample, axis=0)))
                yield gx + gy, box

    _, box = max(crops())
    tile = master.crop(box)
    actual = rgba_signature(tile, tile.size)
    src = tuple(v / s for v, s in zip(box, (rx, ry, rx, ry), strict=True))
    # 同一像素网格上的局部重采样，不分配额外的全分辨率副本。
    for method in (
        Image.Resampling.LANCZOS,
        Image.Resampling.BICUBIC,
        Image.Resampling.BILINEAR,
        Image.Resampling.NEAREST,
    ):
        projected = preview.resize(tile.size, method, box=src)
        if np.mean(np.abs(actual - rgba_signature(projected, tile.size))) < 0.18:
            raise StudioError("附件疑似底图的直接放大版，请使用未缩小的原片。")
    small = tile.resize(
        (max(1, round(tile.width / rx)), max(1, round(tile.height / ry))), Image.Resampling.LANCZOS
    )
    if np.percentile(np.abs(actual - rgba_signature(small, tile.size)).max(axis=2), 99.5) < 4:
        raise StudioError("高清附件未检出足够新增细节，请使用相机原片或移除附件。")
