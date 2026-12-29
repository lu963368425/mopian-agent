"""所有品类仅从合格底片读取 5×4 个区域的平均色，在本机绘制连续光场和台面。"""

import numpy as np
from PIL import Image

from app.domain.design.models import SIZE, Style

# 光源色、墙面色及暗部色。场景生成失败时仍能本地构造纯空景。
TONES = {
    Style.WARM: ((255, 218, 129), (245, 116, 26), (158, 44, 13)),
    Style.COOL: ((222, 251, 255), (115, 196, 233), (19, 80, 132)),
    Style.GARDEN: ((254, 243, 191), (169, 190, 105), (55, 102, 65)),
}


def studio_light(style, sample=None, left=False):
    # 严格限制自由度。即使模型未按要求输出空景，模型的物体也无法直接进入画面。
    size = SIZE // 2
    y, x = np.mgrid[0 : 1 : complex(size), 0 : 1 : complex(size)].astype(np.float32)
    if left:
        x = 1 - x
    bright, mid, dark = np.array(TONES[style], dtype=np.float32)
    halo = np.exp(-((x - 0.64) ** 2 / 0.23 + (y - 0.27) ** 2 / 0.34))
    shade = np.clip(y * 0.8 + 0.24 * x, 0, 1)
    wall = mid + (dark - mid) * shade[..., None] + (bright - mid) * halo[..., None] * 0.55
    if sample:
        with Image.open(sample) as src:
            colors = src.convert("RGB").resize((5, 4), Image.Resampling.BOX)
        field = np.asarray(colors.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
        wall = wall * 0.4 + field * 0.6
    # 斜向窗光、柔和的接地反光和弧形影棚墙。
    axis = x + 0.61 * y
    shaft = 0.21 * np.exp(-(((axis - 0.54) / 0.15) ** 2)) + 0.1 * np.exp(
        -(((axis - 0.78) / 0.05) ** 2)
    )
    wall += (255 - wall) * shaft[..., None]
    edge = 0.81 - 0.055 * (x - 0.38) ** 2
    depth = np.clip((y - edge) * 5, 0, 1)
    floor = wall * 0.40 + (0.58 * bright + 0.42 * mid) * 0.60
    floor *= (1.1 - 0.24 * depth - 0.18 * x + 0.1 * np.cos(8 * axis))[..., None]
    mix = np.clip((y - edge) * 190 + 0.5, 0, 1)[..., None]
    canvas = wall * (1 - mix) + floor * mix
    canvas *= (1 + np.random.default_rng(12).normal(0, 0.006, (size, size, 1))).astype(np.float32)
    return Image.fromarray(np.uint8(canvas.clip(0, 255))).resize(
        (SIZE, SIZE), Image.Resampling.BICUBIC
    )
