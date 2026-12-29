"""线上素材先与本轮底图在同一向量空间比较，只有通过的画面可写库。"""

import logging
from dataclasses import dataclass

import numpy as np
from PIL import ImageOps

from app.application.retrieval.design_quality import aesthetics, ocr_summary, reject_design
from app.infrastructure.embedding.clip_model import CATEGORIES, unit
from app.infrastructure.embedding.visual_encoder import design_vector, rgb
from app.infrastructure.vision.reference_vision import inspect_gallery

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Match:
    cosine: float
    quality: float | None


class CandidateMatcher:
    def __init__(self, index, image, subject, context=None, binary=None):
        self.subject = subject.convert("RGBA")
        self.binary = binary
        self.index = index
        self.model = None
        self.target = None
        if hasattr(index, "online_model"):
            try:
                model = index.online_model()
                if context is not None:
                    self.vector = context.visual
                else:
                    flat = ImageOps.expand(
                        rgb(subject), border=max(subject.size) // 10, fill="white"
                    )
                    full, cut = model.images([image, flat])
                    self.vector = unit(0.45 * full + 0.55 * cut)
                self.model = model
            except Exception as exc:  # noqa: BLE001 - 仍然必须通过本地向量门槛
                logger.warning("在线候选降级为本地外观向量 %s", type(exc).__name__)
        if self.model is None:
            self.vector = design_vector(rgb(image))

    @property
    def label(self):
        return "CLIP" if self.model else "外观向量"

    def set_target(self, terms):
        if not self.model:
            return
        if terms.category in CATEGORIES:
            self.target = self.index.classes[CATEGORIES.index(terms.category)]
        else:
            label = terms.english or terms.category
            if label.isascii():
                try:
                    self.target = self.model.texts(["a product photo of a " + label])[0]
                except Exception as exc:  # noqa: BLE001 - 图像比对不依赖额外的品名向量
                    logger.warning("品名编码失败，继续图像比对 %s", type(exc).__name__)

    def compare(self, frames):
        images = [f.rgb for f in frames]
        if not images:
            return []
        if self.model:
            matrix = self.model.images(images)
        else:
            matrix = np.stack([design_vector(pic) for pic in images])
        scores = matrix @ self.vector
        readings = (
            inspect_gallery(self.binary, self.subject, images)
            if self.binary
            else [{} for _ in images]
        )
        return [
            self._match(f, vec, float(np.clip(score, -1, 1)), reading)
            for f, vec, score, reading in zip(frames, matrix, scores, readings, strict=True)
        ]

    def _match(self, frame, vec, score, reading):
        main = frame.role == "主图"
        threshold = (0.50 if main else 0.38) if self.model else (0.64 if main else 0.48)
        if not np.isfinite(score) or score < threshold:
            return None
        ocr = ocr_summary(reading)
        if ocr[2] or ocr[0] >= 15 or ocr[1] >= 200:
            return None
        margin = style = 0.0
        if self.model:
            # 仅靠图像余弦容易把白底键盘和白底背包混在一起。对强烈的异类证据额外否决。
            if self.target is not None and score < 0.90:
                best = float(max(self.index.classes @ vec))
                expected = float(self.target @ vec)
                if best > 0.26 and best - expected > 0.065:
                    return None
            margin = float(max(self.index.bad @ vec) - max(self.index.good @ vec))
            style = float(max(self.index.art @ vec) - max(self.index.clutter @ vec))
        if main:
            # 近乎同一外形的极简主图也可能像图标。仅在少字且高度匹配时放宽图标判别。
            if (margin > 0.025 and (score < 0.93 or ocr[0] > 2)) or (margin > 0 and ocr[0] >= 8):
                return None
            return Match(score, None)
        if reject_design(frame.rgb, ocr, margin) or (margin > 0 and style < -0.035):
            return None
        quality = aesthetics(frame.rgb, ocr, margin, style)
        if quality < 0.40:
            return None
        return Match(score, round(quality, 4))
