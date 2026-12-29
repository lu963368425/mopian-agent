"""Screen brand photos offline, then materialize an isolated, incremental design snapshot."""

import argparse
import hashlib
import shutil
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

import numpy as np

from app.application.retrieval.design_quality import aesthetics, ocr_summary, reject_design
from app.domain.catalog.catalog import ProductRecord
from app.infrastructure.commerce.public_catalog import FileRejected, decode_photo
from app.infrastructure.persistence.mysql_sync import commit_image
from app.infrastructure.vector.semantic_index import SemanticIndex, read_cache
from app.infrastructure.vision.reference_vision import inspect_gallery
from eval.blind import load_blind
from eval.suite import (
    FILES,
    RUNTIME,
    SNAP,
    Holdout,
    SQLiteVectorIndex,
    digest,
    load_cases,
    products,
    read,
    save,
)
from eval.trial import EXPANDED
from scripts import design_ocr, semantic_index
from scripts.expand_designs import CACHE, candidates
from scripts.import_products import catalog_session

MODEL = RUNTIME / "models/clip-b32"
SCORES = CACHE / "scores.txt"


def screen():
    index = SemanticIndex(SNAP, MODEL)
    model = index.online_model()
    cache = read_cache(SNAP / FILES[1])
    hold = Holdout(index, products(index))
    excluded = set()
    for case in load_cases() + load_blind():
        hold.begin(case["key"])
        excluded.update(hold.excluded)
    origins = defaultdict(list)
    with index.connect() as db:
        seen = {s for (s,) in db.execute("SELECT digest FROM mysql_image_sync")}
        for ident, b in db.execute("SELECT id,jpeg FROM media WHERE space='subject' AND demo=0"):
            for key in hold.origins[ident]:
                vec = cache.get(hashlib.sha256(b).hexdigest())
                if vec is None:
                    vec = model.images([decode_photo(b)])[0]
                origins[key].append(vec)
    scores = read(SCORES) if SCORES.exists() else {}
    batch = []

    def evaluate():
        photos = [r[-1] for r in batch]
        ocr = inspect_gallery(RUNTIME / "vision", photos[0].convert("RGBA"), photos)
        for (token, key, im), vec, reading in zip(batch, model.images(photos), ocr, strict=True):
            if "lines" not in reading:
                raise RuntimeError("OCR unavailable")
            lines = ocr_summary(reading)
            margin = float(max(index.bad @ vec) - max(index.good @ vec))
            style = float(max(index.art @ vec) - max(index.clutter @ vec))
            quality = aesthetics(im, lines, margin, style)
            match = max(float(v @ vec) for v in origins[key])
            reason = reject_design(im, lines, margin)
            if not reason:
                if min(im.size) < 360 or max(im.size) / min(im.size) > 2:
                    reason = "dimensions"
                elif match < 0.60:
                    reason = "identity"
                elif np.mean(np.asarray(im.convert("L")) > 244) > 0.48:
                    reason = "white"
                elif quality < 0.71 or style < 0.004 or margin > 0:
                    reason = "design"
            scores[token] = {
                "reason": reason,
                "quality": round(quality, 4),
                "match": round(match, 4),
                "style": round(style, 4),
            }
        save(SCORES, scores)
        batch.clear()

    for token, data in candidates():
        if token in scores or not (CACHE / (token + ".json")).exists():
            continue
        path = CACHE / token
        sha = digest(path)
        if read(path.with_suffix(".json")) != {**data, "sha": sha}:
            raise ValueError("cache mismatch")
        key = data["key"]
        if key in excluded or not origins[key] or sha in seen:
            scores[token] = {"reason": "excluded"}
            continue
        try:
            im = decode_photo(path.read_bytes()).convert("RGB")
        except FileRejected:
            scores[token] = {"reason": "invalid"}
            continue
        batch.append((token, key, im))
        if len(batch) == 8:
            evaluate()
    if batch:
        evaluate()
    save(SCORES, scores)
    print(Counter(s["reason"] or "eligible" for s in scores.values()))


def accepted():
    scores = read(SCORES)
    approved = read(SNAP.parent.parent / "suites/brand-art-21.json")
    for token, data in candidates():
        if token in scores and not scores[token]["reason"] and token in approved:
            path = CACHE / token
            sha = digest(path)
            if approved[token] != sha or read(path.with_suffix(".json")) != {**data, "sha": sha}:
                raise ValueError("cache mismatch")
            yield {**data, "sha": sha, "token": token, **scores[token]}


def stage():
    EXPANDED.mkdir()
    with (
        SQLiteVectorIndex(SNAP).connect() as src,
        closing(sqlite3.connect(EXPANDED / FILES[0])) as out,
    ):
        src.backup(out)
        src.row_factory = sqlite3.Row
        catalog = {
            "brand:" + r["listing_id"]: dict(r)
            for r in src.execute("SELECT * FROM catalog_products WHERE platform='brand'")
        }
    for name in FILES[1:]:
        shutil.copyfile(SNAP / name, EXPANDED / name)
    shutil.copytree(SNAP / "queries", EXPANDED / "queries")
    accepted_rows = []
    with catalog_session(EXPANDED, False, None, RUNTIME / "vision") as (importer, index, _):
        for i, row in enumerate(sorted(accepted(), key=lambda r: -r["quality"])):
            record = catalog[row["key"]].copy()
            record.pop("listing_id")
            if record["source"] != row["page"]:
                raise ValueError("来源不一致")
            item = ProductRecord(**record, approved=True, detail_images=[row["url"]])
            events = []
            importer.run(
                [(i, item, "")],
                lambda _, r=row: decode_photo((CACHE / r["token"]).read_bytes()),
                events.append,
            )
            if len(events) != 1 or events[0]["status"] != "design":
                continue
            commit_image(index, (item.key, "detail", row["sha"]), events)
            accepted_rows.append({**row, "asset": events[0]["asset_id"]})
    design_ocr.run(EXPANDED)
    encoder = semantic_index.ClipModel(MODEL)
    with index.connect(write=True) as db:
        for row in accepted_rows:
            jpeg = db.execute(
                "SELECT jpeg FROM media WHERE space='design' AND id=?", (row["asset"],)
            ).fetchone()[0]
            vec = encoder.images([decode_photo(jpeg)])[0]
            db.execute(
                "INSERT INTO embeddings VALUES(?,?,?,?)",
                ("design", row["asset"], semantic_index.VERSION, vec.astype("<f4").tobytes()),
            )
    save(EXPANDED / "additions.json", accepted_rows)
    print(len(accepted_rows), Counter(r["category"] for r in accepted_rows), index.counts())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("screen", "stage"))
    if cli.parse_args().action == "screen":
        screen()
    else:
        stage()
