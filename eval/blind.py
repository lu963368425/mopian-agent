"""Frozen product-family holdout. Only the retrieval adapter sees the exclusion keys."""

import csv
import hashlib
import json
import shutil
from collections import Counter

from .suite import (
    PROMPT,
    ROOT,
    RUNTIME,
    SNAP,
    Holdout,
    SQLiteVectorIndex,
    digest,
    load_cases,
    products,
    read,
    save,
    sources,
)

BLIND = ROOT / "eval/suites/blind-42.json"
SEED = "mopian/independent/21/1/"
N = 42


def order(value):
    return hashlib.sha256((SEED + value).encode()).hexdigest()


def load_blind():
    data = read(BLIND)
    cases = data["cases"]
    if (
        data["prompt"] != PROMPT
        or data["seed"] != SEED
        or len(cases) != N
        or any(c["id"] != f"B{i:03d}" for i, c in enumerate(cases, 1))
        or any(len({c[k] for c in cases + load_cases()}) != N + 100 for k in ("sha256", "key"))
    ):
        raise ValueError("盲测集重复或不完整")
    return cases


class BlindHoldout(Holdout):
    def __init__(self, index, catalog):
        super().__init__(index, catalog)
        self.blind = {c["key"] for c in load_blind()}
        self.pool = (set(), set(), set())
        for key in self.blind:
            self.reserve(key, self.pool)
        # Evaluate near duplicates once per process, not once per query.
        self.blocked = {i for i in self.features if self.duplicate(i, *self.pool[1:])}

    def reserve(self, key, pool):
        super().begin(key)
        for union, group in zip(pool, (self.excluded, self.seen, self.digests), strict=True):
            union.update(group)

    def begin(self, key):
        super().begin(key)
        if key in self.blind:
            self.excluded.update(self.pool[0])
            self.seen.update(self.blocked)
            self.digests.update(self.pool[2])

    def duplicate(self, i, seen, files):
        if not hasattr(self, "blocked") or not self.blocked.issubset(seen):
            return super().duplicate(i, seen, files)
        return i in self.blocked or super().duplicate(i, seen - self.blocked, files)


def freeze():
    if BLIND.exists():
        raise FileExistsError(BLIND)
    index = SQLiteVectorIndex(SNAP)
    hold = Holdout(index, products(index))
    past = {c["key"] for c in load_cases()}
    for path in (RUNTIME / "verification").glob("*/results.jsonl"):
        past.update(json.loads(line)["query"] for line in path.read_text().splitlines())
    with (ROOT / "assets/aesthetic/ad-ratings-v1.csv").open() as f:
        ratings = {r["sha256"] for r in csv.DictReader(f)}
    with index.connect() as db:
        for i, b in db.execute("SELECT id,jpeg FROM media WHERE demo=0"):
            if hashlib.sha256(b).hexdigest() in ratings:
                past.update(hold.origins[i])
    keys, seen, files = set(), set(), set()

    def reserve(key):
        hold.begin(key)
        keys.update(hold.excluded)
        seen.update(hold.seen)
        files.update(hold.digests)

    for key in past:
        if key in hold.names:
            reserve(key)
    paths = sources()
    groups = {
        c: sorted(items, key=lambda item: order(item[0] + item[1]))
        for c, items in hold.candidates.items()
    }
    cases = []
    while len(cases) < N:
        before = len(cases)
        for category in sorted(groups, key=order):
            while groups[category]:
                key, sha, asset, _ = groups[category].pop()
                if (
                    sha not in paths
                    or hold.origins[asset] & keys
                    or hold.duplicate(asset, seen, files)
                ):
                    continue
                if digest(paths[sha]) != sha:
                    raise ValueError("原图摘要变化")
                reserve(key)
                cases.append(
                    {
                        "id": f"B{len(cases) + 1:03d}",
                        "key": key,
                        "sha256": sha,
                        "category": category,
                    }
                )
                break
            if len(cases) == N:
                break
        if len(cases) == before:
            raise ValueError("独立样本不足")
    save(BLIND, {"version": 1, "prompt": PROMPT, "seed": SEED, "cases": cases})
    print(Counter(c["category"] for c in cases), digest(BLIND))


def prepare():
    paths = sources()
    for c in load_blind():
        dest = SNAP / "queries" / c["id"]
        if not dest.exists():
            shutil.copyfile(paths[c["sha256"]], dest)
        if digest(dest) != c["sha256"]:
            raise ValueError(c["id"])


if __name__ == "__main__":
    if not BLIND.exists():
        freeze()
    prepare()
