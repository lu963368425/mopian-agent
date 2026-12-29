"""Compare P20 and P21. Only allow a reviewed, append-only gallery delta."""

import argparse
import io
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from app.application.evaluation import commercial
from app.domain.design.models import CampaignReview

from . import layout, report
from .blind import BLIND, BlindHoldout, load_blind
from .contracts import check_row, get_run, verify_hits
from .metrics import compatible, gates
from .suite import (
    FILES,
    ROOT,
    RUNS,
    SNAP,
    SUITE,
    Holdout,
    SQLiteVectorIndex,
    digest,
    load_cases,
    products,
    read,
    save,
)
from .trial import EXPANDED


def validate_delta():
    rows = read(EXPANDED / "additions.json")
    approved = read(SUITE.parent / "brand-art-21.json")
    ids = {r["asset"] for r in rows}
    if len(ids) != len(rows) or not ids or any(approved.get(r["token"]) != r["sha"] for r in rows):
        raise ValueError("新增图不在审核清单或存在重复")
    with SQLiteVectorIndex(EXPANDED).connect() as db:
        db.execute("ATTACH DATABASE ? AS old", ((SNAP / FILES[0]).resolve().as_uri() + "?mode=ro",))
        for table in ("media", "embeddings", "mysql_image_sync", "catalog_products"):
            if db.execute(
                f"SELECT * FROM old.{table} EXCEPT SELECT * FROM main.{table} LIMIT 1"
            ).fetchone():
                raise ValueError("旧图库发生变动")
        delta = set(
            db.execute(
                "SELECT id,space,product_id FROM main.media EXCEPT SELECT id,space,product_id FROM old.media"
            )
        )
        if delta != {(r["asset"], "design", r["key"]) for r in rows}:
            raise ValueError("未声明的图库差异")
        for table, key in (("embeddings", "id"), ("mysql_image_sync", "asset_id")):
            if ids != {
                v[0]
                for v in db.execute(
                    f"SELECT {key} FROM (SELECT * FROM main.{table} EXCEPT SELECT * FROM old.{table})"
                )
            }:
                raise ValueError("增量向量或关联不匹配")
    old = read(SNAP / FILES[2])
    updated = read(EXPANDED / FILES[2])
    if any(updated.get(k) != v for k, v in old.items()) or digest(SNAP / FILES[1]) != digest(
        EXPANDED / FILES[1]
    ):
        raise ValueError("原始语义缓存或 OCR 改变")
    return rows


def checked(blind):
    names = ("blind-p20", "blind-p21") if blind else ("p20-isolated", "dev-p21")
    runs = []
    batches = []
    cases = load_blind() if blind else load_cases()
    for name, snapshot in zip(names, (SNAP, EXPANDED), strict=True):
        folder = RUNS / name
        manifest = read(folder / "manifest.json")
        info = manifest["stamp"]
        if name == "p20-isolated":
            get_run(name + "/hybrid")
        if (
            info["count"] != len(cases)
            or info["suite"] != digest(BLIND if blind else SUITE)
            or info["gallery"] != {f: digest(snapshot / f) for f in FILES}
            or info["profiles"] != ["hybrid"]
        ):
            raise ValueError("输入、策略或图库与清单不一致")
        if name != "p20-isolated" and info["trial"] != [
            digest(ROOT / "eval" / f) for f in ("blind.py", "trial.py")
        ]:
            raise ValueError("盲测适配器已变化")
        runs.append((folder, "hybrid", manifest))
        index = SQLiteVectorIndex(snapshot)
        hold = (BlindHoldout if blind else Holdout)(index, products(index))
        with index.connect() as db:
            metadata = {
                i: (s, k, c)
                for i, s, k, c in db.execute(
                    "SELECT id,space,product_id,category FROM media WHERE demo=0"
                )
            }
        seals = read(folder / "complete.json")
        batch = []
        for case in cases:
            if digest(snapshot / "queries" / case["id"]) != case["sha256"]:
                raise ValueError("底图变更")
            row = check_row(folder, case, "hybrid", seals)
            verify_hits(row, hold, metadata)
            if "commercial" in row:
                CampaignReview.model_validate(row["commercial"])
            batch.append(row)
        batches.append(batch)
    a, b = [r[2]["stamp"] for r in runs]
    # Both gallery hashes were authenticated separately, and validate_delta verifies the allowed change.
    compatible({**a, "gallery": b["gallery"]}, b)
    return runs, batches


def diversity(runs, batches):
    # Independent of the online 9x9 review grid. Evaluate all three ad pairs at 8x8.
    values = []
    for (folder, arm, _), batch in zip(runs, batches, strict=True):
        series = {}
        for row in batch:
            if not row["ok"]:
                continue
            ident = row["case"]["id"]
            grids = np.stack(
                [
                    layout.structure(folder / arm / ident / (k + ".jpg"))
                    for k in ("scene", "feature", "detail")
                ]
            )
            corr = (grids @ grids.T)[np.triu_indices(3, 1)]
            row["pixels"]["max_similarity"] = float(corr.max())
            series[ident] = float(corr.mean())
        values.append(series)
    a, b = values
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return None
    delta = np.array([b[k] - a[k] for k in ids])
    ci = np.quantile(
        np.random.default_rng(2101).choice(delta, (2000, len(ids))).mean(axis=1), [0.025, 0.975]
    )
    return {
        "n": len(ids),
        "before": fmean(a[k] for k in ids),
        "after": fmean(b[k] for k in ids),
        "ci95": ci.tolist(),
        "less": int((delta < -0.00001).sum()),
        "more": int((delta > 0.00001).sum()),
    }


def compare(blind):
    data = validate_delta()
    runs, batches = checked(blind)
    refs = [r[0].name + "/hybrid" for r in runs]
    dest = RUNS / ("blind-report" if blind else "dev-report")
    results = report.summary(runs, batches, refs)
    results["policy"]["count"] = len(batches[0])
    results["reasons"] = gates(
        *results["overview"],
        results["paired"],
        results["policy"],
        [m["stamp"] for m in results["manifests"]],
    )
    results["pixels"] = report.pixel_review(runs, batches)
    results["diagnostics"] = {"similar": layout.SIMILAR, "large": layout.LARGE}
    results["pixel_scorer_sha256"] = digest(Path(commercial.__file__))
    results["layout_scorer_sha256"] = digest(Path(layout.__file__))
    added = {r["asset"] for r in data}
    reviews = Counter(r.get("commercial", {}).get("status", "missing") for r in batches[1])
    if set(reviews) - {"passed", "replaced", "retained"}:
        results["reasons"].append("部分套图未完成本地多模态评审")
    info = results["stage21"] = {
        "blind": blind,
        "reviews": dict(reviews),
        "diversity": diversity(runs, batches),
        "assets": len(data),
        "products": len({r["key"] for r in data}),
        "categories": dict(Counter(r["category"] for r in data)),
        "retrieved": sum(any(h["asset"] in added for h in r["design"]) for r in batches[1]),
        "changed": sum(
            a["ok"] and b["ok"] and a["shots"] != b["shots"] for a, b in zip(*batches, strict=True)
        ),
        "delta_sha256": digest(EXPANDED / "additions.json"),
    }
    # The expanded gallery is a strict superset. Both sides' evidence is verified above.
    payload = {**results, **report.evidence(runs, batches, snapshot=EXPANDED)}
    for pair, row in zip(payload["pairs"], batches[1], strict=True):
        pair["audit"] = row.get("commercial")
        for h, v in zip(row["design"], pair["sides"][1]["design_hits"], strict=True):
            v["added"] = h["asset"] in added
    payload["newArt"] = []
    with SQLiteVectorIndex(EXPANDED).connect() as db:
        for r in data:
            jpeg = db.execute("SELECT jpeg FROM media WHERE id=?", (r["asset"],)).fetchone()[0]
            payload["newArt"].append(
                {"image": len(payload["images"]), "category": r["category"], "score": r["quality"]}
            )
            payload["images"].append(report.thumbnail(io.BytesIO(jpeg), 360))
    results["supply"] = payload["supply"]
    dest.mkdir(exist_ok=True)
    save(dest / "summary.json", results)
    report.csv_export(dest / "cases.csv", batches, refs)
    (dest / "report.html").write_text(report.render_html(payload))
    print(refs, results["reasons"], info)
    for s in results["overview"]:
        print(
            {
                k: round(s[k], 5) if s[k] is not None else None
                for k in (
                    "success",
                    "identified",
                    "subject",
                    "design",
                    "aesthetic",
                    "consistency",
                    "render",
                    "render_p95",
                    "requests",
                )
            }
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--blind", action="store_true")
    compare(cli.parse_args().blind)
