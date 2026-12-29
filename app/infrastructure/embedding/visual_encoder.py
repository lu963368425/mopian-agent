"""主体看前景轮廓、颜色与 Vision 特征。设计看完整画面色彩、布局与边缘分布。"""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from app.domain.design.models import StudioError, Style
from app.domain.retrieval.visual import Space, Vectors
from app.infrastructure.config import ASSETS

SUBJECT = "subject-mask16-edge8-color64-v1"
VISION = "subject-vision-r2-white512-v1"
DESIGN = "design-color8-layout8-edge8-v1"
DIMS = {SUBJECT: 16 * 16 + 8 * 8 + 64, VISION: 768, DESIGN: 8 * 8 * 3 + 8 * 8 * 2 + 8 * 8}
KEYS = {"subject": {SUBJECT, VISION}, "design": {DESIGN}}


def normalized(x):
    x = np.asarray(x, dtype="<f4").ravel()
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length < 1e-8:
        raise StudioError("图片没有可用特征。")
    return x / length


def component(x):
    # 平坦区域可以没有边缘。保留零分量，整张图最后再归一化。
    return normalized(x) if np.any(x) else x.ravel()


def validate(key, vector):
    if (
        key not in DIMS
        or vector.shape != (DIMS[key],)
        or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4)
    ):
        raise StudioError("图片向量维度或归一化不符合索引版本。")


def rgb(image):
    image = image.convert("RGBA")
    bg = Image.new("RGB", image.size, "white")
    bg.paste(image, mask=image.getchannel("A"))
    return bg


def blocks(data):
    return data.reshape(8, 12, 8, 12).mean(axis=(1, 3))


def edges(data):
    gray = data @ [0.299, 0.587, 0.114]
    dy, dx = np.gradient(gray)
    return component(blocks(np.hypot(dx, dy)))


def subject_vector(square):
    small = square.resize((96, 96), Image.Resampling.LANCZOS)
    alpha = np.asarray(small.getchannel("A"))
    silhouette = np.asarray(small.getchannel("A").resize((16, 16)), dtype=float)
    data = np.asarray(small)[:, :, :3]
    colors = np.histogramdd(data[alpha > 64], bins=4, range=((0, 256),) * 3)[0]
    contours = edges(np.asarray(rgb(small), dtype=float))
    return normalized(
        np.concatenate([component(silhouette), 0.72 * contours, 0.7 * component(np.sqrt(colors))])
    )


def design_vector(image, palette=None):
    """用空间颜色分布和局部对比度表示留白与排版。指定风格仅替换配色查询分量。"""
    pixels = np.asarray(rgb(image.resize((96, 96))), dtype=float)
    palette_pixels = (
        np.asarray(palette.resize((96, 96)).convert("RGB"), dtype=float) if palette else pixels
    )
    red, green, blue = palette_pixels.transpose((2, 0, 1))
    colors = np.stack(
        [
            blocks((red + green + blue) / 3 - 128),
            blocks((red - blue) * 3),
            blocks((green - (red + blue) / 2) * 4),
        ]
    )
    border = np.concatenate(
        (
            pixels[:6],
            pixels[-6:],
            pixels[:, :6].transpose(1, 0, 2),
            pixels[:, -6:].transpose(1, 0, 2),
        )
    )
    background = np.median(border, axis=(0, 1))
    distance = np.linalg.norm(pixels - background, axis=2)
    occupied = blocks(np.clip((distance - 16) / 64, 0, 1))
    return normalized(
        np.concatenate(
            [
                component(colors),
                0.72 * component(occupied),
                0.5 * component(1 - occupied),
                0.65 * edges(pixels),
            ]
        )
    )


class VisualEncoder:
    def __init__(self, binary: Path | None = None):
        self.binary = binary

    def _vision(self, square):
        if not self.binary or not self.binary.is_file():
            return None
        with TemporaryDirectory(prefix="mopian-vector-") as folder:
            path = Path(folder) / "subject.png"
            rgb(square).save(path)
            try:
                data = subprocess.run(
                    [str(self.binary), "--embed", str(path)],
                    capture_output=True,
                    check=True,
                    timeout=15,
                ).stdout
            except (subprocess.SubprocessError, OSError):
                return None
        if len(data) != DIMS[VISION] * 4:
            return None
        return normalized(np.frombuffer(data, dtype="<f4"))

    def embed(self, space: Space, image: Image.Image, style: Style | None = None) -> Vectors:
        if space == "subject":
            square = ImageOps.pad(
                image.convert("RGBA"),
                (512, 512),
                method=Image.Resampling.LANCZOS,
                color=(255, 255, 255, 0),
            )
            result = {SUBJECT: subject_vector(square)}
            vision = self._vision(square)
            if vision is not None:
                result[VISION] = vision
        elif space == "design":
            if style:
                path = {Style.GARDEN: "daylight", Style.WARM: "warm", Style.COOL: "cool"}[style]
                with Image.open(ASSETS / f"{path}.png") as palette:
                    result = {DESIGN: design_vector(image, palette)}
            else:
                result = {DESIGN: design_vector(image)}
        else:
            raise StudioError("未知的向量库。")
        for key, value in result.items():
            validate(key, value)
        return result
