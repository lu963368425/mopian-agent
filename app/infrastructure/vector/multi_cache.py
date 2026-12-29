"""A derived, content-addressed cache. No schema changes and no writes from the API."""

import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from app.infrastructure.embedding.multichannel import VERSION


def read_vectors(path):
    with np.load(path, allow_pickle=False) as raw:
        keys = raw["keys"].tolist()
        if str(raw["version"]) != VERSION or len(set(keys)) != len(keys):
            raise ValueError("多路缓存版本或主键无效")
        sig, dino = raw["sig"], raw["dino"]
        for mat, width in ((sig, 768), (dino, 384)):
            if (
                mat.dtype != np.float32
                or mat.shape != (len(keys), width)
                or not np.allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-4)
            ):
                raise ValueError("多路缓存向量损坏")
    return dict(zip(keys, zip(sig, dino, strict=True), strict=True))


def encode_missing(cache, pictures, model, progress=None):
    todo = [k for k in pictures if k not in cache]
    for pos in range(0, len(todo), 8):
        keys = todo[pos : pos + 8]
        images = [Image.open(io.BytesIO(pictures[k])).convert("RGB") for k in keys]
        sig, dino = model.images(images)
        cache.update(zip(keys, zip(sig, dino, strict=True), strict=True))
        if progress and pos % 128 == 0:
            progress(pos, len(todo))


def publish(path, cache, keys):
    path.parent.mkdir(exist_ok=True, parents=True)
    sig, dino = zip(*(cache[k] for k in keys), strict=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / path.name
        np.savez(dest, version=VERSION, keys=list(keys), sig=np.stack(sig), dino=np.stack(dino))
        dest.chmod(0o600)
        read_vectors(dest)
        dest.replace(path)
