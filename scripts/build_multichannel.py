"""Derive NPZ files from read-only galleries. Existing CLIP files remain untouched."""

import argparse
import hashlib
from zipfile import BadZipFile

from app.infrastructure.config import ROOT, Settings
from app.infrastructure.embedding.multichannel import VisualPair
from app.infrastructure.vector.multi_cache import encode_missing, publish, read_vectors
from app.infrastructure.vector.vector_index import SQLiteVectorIndex


def build(targets):
    model = VisualPair(ROOT / "runtime/models/multichannel")
    cache = {}
    for data, path in targets:
        existing = {}
        if path.is_file():
            try:
                existing = read_vectors(path)
                cache.update(existing)
            except (BadZipFile, KeyError, ValueError, EOFError, TypeError):
                print("已有缓存损坏或版本不符，重新生成", path, flush=True)
        with SQLiteVectorIndex(data).connect() as db:
            pictures = {
                hashlib.sha256(b).hexdigest(): b
                for (b,) in db.execute("SELECT jpeg FROM media WHERE demo=0 ORDER BY space,id")
            }
        if not pictures:
            raise ValueError("没有正式素材")
        print(path, len(pictures), "待编码", len(pictures.keys() - cache.keys()), flush=True)
        encode_missing(cache, pictures, model, lambda n, total: print(n, total, flush=True))
        if existing.keys() != pictures.keys():
            publish(path, cache, pictures)
        print("已校验", len(pictures), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--eval", action="store_true", help="生成独立的冻结评测索引")
    cli.add_argument("--local", action="store_true", help="生成本机服务的检索缓存")
    args = cli.parse_args()
    targets = []
    if args.eval:
        from eval.trial import EXPANDED

        targets.append((EXPANDED, ROOT / "eval/runs/multichannel/vectors.npz"))
    if args.local:
        data = Settings.load().data
        targets.append((data, data / "multichannel-v1.npz"))
    if not targets:
        cli.error("请指定 --eval 或 --local")
    build(targets)
