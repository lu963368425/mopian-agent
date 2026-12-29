"""Local-only feature extractors. The CLIP encoder and its cache stay independent."""

import hashlib
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from app.application.harness.trace import measured
from app.infrastructure.embedding.clip_model import session
from app.infrastructure.embedding.multichannel_weights import FILES, verify
from app.infrastructure.embedding.visual_encoder import rgb
from app.infrastructure.inference.client import bind

VERSION = (
    "siglip2-pad256+dino2-cls-pad224-v1:"
    + hashlib.sha256("".join(digest for _, digest in FILES.values()).encode()).hexdigest()
)
IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def unit(x, width):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if x.shape[-1] != width or not np.isfinite(n).all() or (n < 1e-6).any():
        raise ValueError("多路检索向量无效")
    return x / n


def batch(images, size, resample):
    # Preserve the silhouette of tall packages and both ends of long product panels.
    pixels = [
        np.asarray(ImageOps.pad(rgb(x), (size, size), method=resample, color="white"))
        for x in images
    ]
    return np.stack(pixels).astype(np.float32) / 255


class VisualPair:
    def __init__(self, root):
        self.remote = bind("pair", root, type(self))
        if self.remote:
            return
        for name in ("siglip2.onnx", "dinov2.onnx"):
            verify(root / name)
        self.sig = session(root / "siglip2.onnx")
        self.dino = session(root / "dinov2.onnx")
        self.lock = Lock()

    @measured("local.siglip2_dinov2.images")
    def images(self, images):
        if self.remote:
            return self.remote("pair", images)
        sig = (batch(images, 256, Image.Resampling.BILINEAR) - 0.5) * 2
        dino = (batch(images, 224, Image.Resampling.BICUBIC) - IMAGENET) / STD
        with self.lock:
            s = self.sig.run(["pooler_output"], {"pixel_values": sig.transpose(0, 3, 1, 2).copy()})[
                0
            ]
            d = self.dino.run(
                ["last_hidden_state"], {"pixel_values": dino.transpose(0, 3, 1, 2).copy()}
            )[0][:, 0]
        return unit(s, 768), unit(d, 384)


class SigText:
    def __init__(self, root):
        self.remote = bind("sig_text", root, type(self))
        if self.remote:
            return
        from tokenizers import Tokenizer

        for name in ("tokenizer.json", "text.onnx"):
            verify(root / name)
        self.net = session(root / "text.onnx")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=64)
        self.tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")

    @measured("local.siglip2.text")
    def encode(self, phrases):
        if self.remote:
            return self.remote("sig_text", phrases)
        ids = np.array(
            [x.ids for x in self.tokenizer.encode_batch([p.lower() for p in phrases])],
            dtype=np.int64,
        )
        return unit(
            np.concatenate(
                [
                    self.net.run(["pooler_output"], {"input_ids": ids[i : i + 8]})[0]
                    for i in range(0, len(ids), 8)
                ]
            ),
            768,
        )
