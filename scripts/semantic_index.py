"""生成可重建的本地语义向量缓存。按图片内容增量更新，临时文件写完再替换。"""

import argparse
import hashlib
import io
import os
import tempfile
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from app.infrastructure.config import ROOT, Settings
from app.infrastructure.embedding.clip_model import (
    FILES,
    MODEL,
    REVISION,
    VERSION,
    ClipModel,
    verify,
)
from app.infrastructure.vector.semantic_index import read_cache
from app.infrastructure.vector.vector_index import SQLiteVectorIndex


def download(root: Path):
    root.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        dest = root / name
        if dest.exists():
            verify(dest, digest)
            continue
        part = "onnx/" if name.endswith(".onnx") else ""
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / name
            with (
                urlopen(
                    f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{part}{name}", timeout=180
                ) as src,
                path.open("wb") as out,
            ):
                copyfileobj(src, out)
            verify(path, digest)
            os.replace(path, dest)


def build(data, model):
    dest = data / "semantic-v1.npz"
    cache = {}
    if dest.is_file():
        try:
            cache = read_cache(dest)
        except (ValueError, KeyError, BadZipFile, EOFError, TypeError):
            print("缓存版本不符或内容损坏，将从图库重建。")
    with SQLiteVectorIndex(data).connect() as db:
        pictures = {
            hashlib.sha256(b).hexdigest(): b
            for (b,) in db.execute("SELECT jpeg FROM media WHERE demo=0 ORDER BY space,id")
        }
    todo = [k for k in pictures if k not in cache]
    if not pictures:
        raise ValueError("没有正式素材")
    print(f"总图数 {len(pictures)}，增量 {len(todo)}", flush=True)
    if pictures.keys() == cache.keys():
        return
    for pos in range(0, len(todo), 8):
        batch = todo[pos : pos + 8]
        images = [Image.open(io.BytesIO(pictures[k])).convert("RGB") for k in batch]
        cache.update(zip(batch, model.images(images), strict=True))
        if pos % 128 == 0:
            print(pos, flush=True)
    matrix = np.stack([cache[k] for k in pictures])
    if matrix.shape != (len(pictures), 512) or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-4
    ):
        raise ValueError("有无效向量，请检查语义缓存")
    with tempfile.TemporaryDirectory(dir=data) as temp:
        file = Path(temp) / dest.name
        np.savez(file, version=VERSION, keys=list(pictures), vectors=matrix)
        file.chmod(0o600)
        os.replace(file, dest)
    print("已更新", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="从固定版本安装 CLIP 权重")
    args = parser.parse_args()
    root = ROOT / "runtime/models/clip-b32"
    if args.download:
        download(root)
    build(Settings.load().data, ClipModel(root))
