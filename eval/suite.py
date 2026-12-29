"""Frozen inputs and gallery. Never use the service's writable data directory as a job store."""

import hashlib
import json
import shutil
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from app.infrastructure.persistence.mysql_sync import VERSION
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from scripts.evaluate_retrieval import Holdout, near

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
RUNS = ROOT / "eval/runs"
SUITE = ROOT / "eval/suites/commerce-100.json"
SNAP = RUNS / "gallery"
FILES = ("visual-library.sqlite3", "semantic-v1.npz", "design-ocr-v1.json")
SEED = "mopian/commerce-100/v1/"
PROMPT = "请参考本地双库，帮我制作一套商品展示图。"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def products(index):
    with index.connect() as db:
        catalog = {
            f"{platform}:{listing}": SimpleNamespace(
                title=title, brand=brand or "", main_images=[], detail_images=[]
            )
            for platform, listing, title, brand in db.execute(
                "SELECT platform,listing_id,title,brand FROM catalog_products"
            )
        }
        for key, role, sha in db.execute(
            "SELECT product_key,role,digest FROM mysql_image_sync WHERE version=?", (VERSION,)
        ):
            p = catalog[key]
            (p.main_images if role == "main" else p.detail_images).append(sha)
    return catalog


def sources():
    return {
        p.stem: p
        for export in ("catalog-preview-03", "pdd-snacks-02")
        for p in (RUNTIME / export / "images").glob("*")
        if p.is_file()
    }


def freeze():
    if SUITE.exists():
        raise FileExistsError("已冻结的测试集不能被覆盖")
    index = SQLiteVectorIndex(SNAP)
    hold = Holdout(index, products(index))
    paths = sources()
    groups = defaultdict(list)
    for category, items in hold.candidates.items():
        for key, sha, asset, _ in items:
            if sha in paths:
                groups[category].append((key, sha, asset))

    def order(value):
        return hashlib.sha256((SEED + value).encode()).hexdigest()

    # Equal allocation by category, distribute the remaining places by seeded category order.
    taken, names, photos, cases = set(), set(), [], []
    base, extra = divmod(100, len(groups))
    for i, category in enumerate(sorted(groups, key=order)):
        quota = base + int(i < extra)
        for key, sha, asset in sorted(groups[category], key=lambda row: order(row[0])):
            family = {hold.names[k] for k in hold.origins[asset]}
            photo = hold.features[asset][1]
            if (
                taken & hold.origins[asset]
                or names & family
                or any(near(photo, other) for other in photos)
            ):
                continue
            if digest(paths[sha]) != sha:
                raise ValueError("原图校验失败")
            taken.update(hold.origins[asset])
            names.update(family)
            photos.append(photo)
            cases.append(
                {"id": f"P{len(cases) + 1:03d}", "key": key, "category": category, "sha256": sha}
            )
            quota -= 1
            if not quota:
                break
        if quota:
            raise ValueError(f"{category} 去重后样本不足")
    save(SUITE, {"version": 1, "seed": SEED, "prompt": PROMPT, "cases": cases})


def load_cases():
    suite = read(SUITE)
    cases = suite["cases"]
    if (
        suite["version"] != 1
        or suite["prompt"] != PROMPT
        or len(cases) != 100
        or any(len({r[k] for r in cases}) != 100 for k in ("key", "sha256"))
        or any(r["id"] != f"P{i:03d}" for i, r in enumerate(cases, 1))
    ):
        raise ValueError("测试集不完整或重复")
    return cases


def prepare(*, create=False):
    RUNS.mkdir(exist_ok=True)
    if not SNAP.exists():
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=RUNS) as staging:
            temp = Path(staging)
            with (
                closing(sqlite3.connect(f"file:{RUNTIME / FILES[0]}?mode=ro", uri=True)) as src,
                closing(sqlite3.connect(temp / FILES[0])) as dest,
            ):
                src.backup(dest)
            for name in FILES[1:]:
                shutil.copyfile(RUNTIME / name, temp / name)
            temp.rename(SNAP)
    if create:
        freeze()
    paths = sources()
    target = SNAP / "queries"
    target.mkdir(exist_ok=True)
    index = SQLiteVectorIndex(SNAP)
    hold = Holdout(index, products(index))
    candidates = {(k, sha, c) for c, items in hold.candidates.items() for k, sha, *_ in items}
    for case in load_cases():
        sha = case["sha256"]
        if (case["key"], sha, case["category"]) not in candidates:
            raise ValueError(f"{case['id']} 与向量快照不匹配")
        dest = target / case["id"]
        if not dest.exists():
            shutil.copyfile(paths[sha], dest)
        if digest(dest) != sha:
            raise ValueError("测试集图片校验失败")
    print("Suite:", digest(SUITE), "gallery:", index.counts(), flush=True)
