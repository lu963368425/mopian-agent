"""Fit a regularized linear ranker on the versioned, locally rated ad corpus."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from app.infrastructure.config import ASSETS, ROOT
from app.infrastructure.rendering.aesthetic import read_head
from app.infrastructure.vector.semantic_index import read_cache

HEADS = ASSETS / "aesthetic"


def partition(cache, path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [r["sha256"] for r in rows]
    if len(set(keys)) != len(keys) or any(r["split"] not in {"train", "test"} for r in rows):
        raise ValueError("重复标签或未知分组")
    test = np.array([r["split"] == "test" for r in rows])
    scores = np.array([int(r["grade"]) for r in rows], dtype=np.float64)
    if not (test.any() and not test.all() and np.all((1 <= scores) & (scores <= 5))):
        raise ValueError("需提供两组 1–5 分样本")
    if any(k not in cache for k in keys):
        raise ValueError("缺少对应版本的本地图像向量")
    features = np.stack([cache[k] for k in keys]).astype(np.float64)
    if (features[test] @ features[~test].T).max() > 0.955:
        raise ValueError("训练和留出集包含近重复图片")
    return features, scores, test


def fit(x, y):
    """Mean-centered ridge with unpenalized intercept. Inputs are normalized CLIP embeddings."""
    center = x.mean(axis=0)
    z = x - center
    a = np.linalg.solve(z @ z.T + 0.45 * np.eye(len(x)), y - y.mean())
    w = z.T @ a
    return np.r_[w, y.mean() - center @ w].astype("<f4")


def pairwise(y, s):
    i, j = np.where(y[:, None] > y[None, :])
    if not len(i):
        raise ValueError("留出集需要不同等级")
    return len(i), float(np.mean((s[i] > s[j]) + 0.5 * (s[i] == s[j])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "runtime/semantic-v1.npz")
    p.add_argument("--ratings", type=Path, default=HEADS / "ad-ratings-v1.csv")
    p.add_argument("--output", type=Path, help="可选，写入新文件，不能覆盖现有权重")
    args = p.parse_args()
    x, y, test = partition(read_cache(args.cache), args.ratings)
    model = fit(x[~test], y[~test])
    print(f"Train {(~test).sum()}, holdout {test.sum()}")
    for name, head in [
        ("LAION", read_head(HEADS / "sa_0_4_vit_b_32_linear.f32")),
        ("Ad-v1", model),
    ]:
        s = x[test] @ head[:-1] + head[-1]
        n, rate = pairwise(y[test], s)
        print(
            f"{name}: pairs={n}, agreement={rate:.4f}, Pearson={np.corrcoef(s, y[test])[0, 1]:.4f}"
        )
    raw = model.tobytes()
    print("sha256", hashlib.sha256(raw).hexdigest())
    if args.output is not None:
        with args.output.open("xb") as out:
            out.write(raw)


if __name__ == "__main__":
    main()
