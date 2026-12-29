"""手动导入和平台采集共用同一套预处理、编码和缩略图规则。"""

import io
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from app.domain.design.models import StudioError, Style
from app.domain.retrieval.visual import Asset, ImageEmbedder, ImageVectorIndex, Space


class UnsuitableSubject(StudioError):
    """商品照片无法分离出可靠前景。"""


class VisualLibrary:
    def __init__(self, index: ImageVectorIndex, encoder: ImageEmbedder):
        self.index = index
        self.encoder = encoder

    def prepare(self, asset: Asset, image: Image.Image, vision):
        image = image.convert("RGBA")
        if asset.space == "subject":
            with TemporaryDirectory(prefix="mopian-import-") as work:
                path = Path(work) / "input.png"
                image.save(path)
                try:
                    _, image = vision.analyze(path, image, asset.title)
                except StudioError as exc:
                    raise UnsuitableSubject(str(exc)) from exc
        vectors = self.encoder.embed(asset.space, image)
        small = image.convert("RGBA")
        small.thumbnail((640, 640), Image.Resampling.LANCZOS)
        pad = max(small.size) // 10 if asset.space == "subject" else 0
        canvas = Image.new("RGB", (small.width + 2 * pad, small.height + 2 * pad), "white")
        canvas.paste(small, (pad, pad), mask=small.getchannel("A"))
        jpeg = io.BytesIO()
        canvas.save(jpeg, "JPEG", quality=90)
        data = jpeg.getvalue()
        if encode := getattr(self.index, "encode_preview", None):
            vectors.update(encode(data))
        return vectors, data

    def add(self, asset: Asset, image: Image.Image, vision):
        vectors, jpeg = self.prepare(asset, image, vision)
        self.index.upsert(asset, vectors, jpeg)
        return sorted(vectors)

    def search(
        self,
        space: Space,
        image: Image.Image,
        category: str,
        limit: int,
        style: Style | None = None,
        *,
        same_category: bool = False,
        context=None,
    ):
        if not 1 <= limit <= 6:
            raise StudioError("每个库最多返回六个候选。")
        vectors = self.encoder.embed(space, image, style)
        hits = self.index.search(
            space,
            vectors,
            category,
            limit,
            0.55 if space == "subject" else 0.28,
            same_category=same_category,
            **({"context": context} if context is not None else {}),
        )
        # 未识别品类时不能将单个示例当作任意商品的近邻。
        return [h for h in hits if not h.asset.demo or category or h.score >= 0.95]
