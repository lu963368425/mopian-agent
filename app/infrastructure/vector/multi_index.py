"""Bind cached SigLIP 2 and DINOv2 matrices to the exact CLIP snapshot order."""

from dataclasses import replace

import numpy as np

from app.application.retrieval.fusion import terms
from app.domain.catalog.discovery import QUERIES
from app.infrastructure.embedding.multichannel import SigText, VisualPair, unit
from app.infrastructure.vector.multi_cache import encode_missing, read_vectors
from app.infrastructure.vision.paddle import PaddleReader


class MultiIndex:
    def __init__(self, root):
        self.images = VisualPair(root)
        self.ocr = PaddleReader(root)
        self.text = SigText(root)
        labels = [
            p for cn, en in QUERIES.items() for p in (f"a product photo of {en}", f"{cn}商品实拍")
        ]
        self.classes = unit(
            self.text.encode(labels).reshape(len(QUERIES), 2, 768).mean(axis=1), 768
        )
        self.extra = {}

    def bind(self, galleries, cache_file, pictures, keys):
        cache = read_vectors(cache_file)
        cache.update(self.extra)
        pending = {key: blob for key, blob in pictures.items() if key not in cache}
        if len(pending) > 64:
            raise ValueError("多路缓存落后过多，请离线重建")
        encode_missing(cache, pending, self.images)
        # Keep only incremental features while the current process is alive.
        self.extra = {k: cache[k] for k in pictures if k in pending or k in self.extra}
        result = {}
        for space, g in galleries.items():
            sig, dino = zip(*(cache[keys[space, a.asset_id]] for a in g.assets), strict=True)
            bank = {
                "sig": np.stack(sig),
                "dino": np.stack(dino),
                "terms": [terms(a.title) for a in g.assets],
                "eligible": np.ones(len(g.assets), dtype=bool),
            }
            result[space] = replace(g, multi=bank)
        return result

    def query(self, photo, crop, text):
        s, d = self.images.images([photo, crop])
        reading = self.ocr.read(photo)
        sig = unit(0.45 * s[0] + 0.55 * s[1], 768)
        # Encode the actual Chinese brief, omitting generic requests for a product set.
        intent = None
        if text and any(
            t in text.lower()
            for t in (
                "背景",
                "风格",
                "场景",
                "暖",
                "冷",
                "极简",
                "自然",
                "光",
                "户外",
                "特写",
                "桌面",
                "模特",
                "海报",
                "露营",
                "rgb",
                "电竞",
                "复古",
                "清新",
                "质感",
                "studio",
                "outdoor",
            )
        ):
            intent = self.text.encode([text[:160]])[0]
        return {
            "sig": sig,
            "dino": unit(0.3 * d[0] + 0.7 * d[1], 384),
            "tokens": sorted(terms(reading))[:96],
            "intent": intent,
        }, reading
