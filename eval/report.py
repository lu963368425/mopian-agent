"""Build an offline, shareable comparison, a machine summary and a per-case CSV."""

import base64
import csv
import io
import json
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageOps

from app.application.evaluation import commercial

from . import layout
from .contracts import checked_pair
from .metrics import PAIRED, SPACES, VIEWS, gates, measure, pair_delta, summarize
from .runner import location
from .suite import RUNS, SNAP, SQLiteVectorIndex, digest, read, save

HERE = Path(__file__).parent


def thumbnail(source, edge):
    with Image.open(source) as image:
        image.draft("RGB", (edge, edge))
        pic = ImageOps.exif_transpose(image)
        if "A" in pic.getbands() or "transparency" in pic.info:
            pic = pic.convert("RGBA")
            pic.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", pic.size, "white")
            canvas.paste(pic, mask=pic.getchannel("A"))
            pic = canvas
        else:
            pic = pic.convert("RGB")
            pic.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        pic.save(buffer, "WEBP", quality=81, method=2)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


PIXEL_KEYS = (
    "white_extent",
    "white_occupancy",
    "border_clean",
    "center_offset",
    "minimum_difference",
    "layout_similarity",
    "enlargement",
)


def pixel_review(runs, batches):
    """Review A and B with identical checks, keeping the sealed evidence read-only."""
    stats = []
    for (root, arm, _), rows in zip(runs, batches, strict=True):
        checked = []
        for row in rows:
            if row["ok"]:
                ident = row["case"]["id"]
                folder = root / arm / ident
                record = commercial.review_pixels(folder).model_dump()
                record.update(layout.diagnose(folder, SNAP / "queries" / ident, record))
                row["pixels"] = record
                checked.append(record)
        stats.append(
            {
                "n": len(checked),
                "flagged": sum(bool(item["flags"]) for item in checked),
                "layout_count": sum(
                    item["layout_similarity"] >= layout.SIMILAR for item in checked
                ),
                "enlarged_count": sum(item["enlargement"] >= layout.LARGE for item in checked),
                **{k: fmean(item[k] for item in checked) if checked else None for k in PIXEL_KEYS},
            }
        )
    return stats


def calibration(dest, rows, images):
    """Pay-per-call evidence is a separate cohort, never a paired sample."""
    source = dest / "live.json"
    if not source.is_file():
        return None
    frozen = HERE / "baselines" / (dest.name + ".json")
    baseline = read(frozen) if frozen.is_file() else {}
    if baseline and digest(source) != baseline["receipt_sha256"]:
        raise ValueError("真实模型校准记录有变更")
    live = read(source)
    idx = next((i for i, r in enumerate(rows) if live["case"] == r["case"]), None)
    if idx is None:
        raise ValueError("校准样本不在本批中")
    pictures = {}
    files = {f"{k}.jpg": live["shots"][k]["sha256"] for k in VIEWS} if live["ok"] else {}
    if live.get("plate_sha256"):
        files["plate.png"] = live["plate_sha256"]
    for name, sha in files.items():
        if digest(dest / name) != sha:
            raise ValueError("真实模型图像与记录不一致")
        pictures[name] = len(images)
        images.append(thumbnail(dest / name, 800))
    candidates = {}
    if live["ok"]:
        with SQLiteVectorIndex(SNAP).connect() as db:
            for space in SPACES:
                hits = []
                for hit in live[space]:
                    asset = db.execute(
                        "SELECT jpeg,category FROM media WHERE id=? AND space=?",
                        (hit["asset"], space),
                    ).fetchone()
                    if asset is None or asset[1] != hit["category"]:
                        raise ValueError("实测候选与图库不一致")
                    hits.append({"image": len(images), "category": asset[1]})
                    images.append(thumbnail(io.BytesIO(asset[0]), 320))
                candidates[space] = hits
    return {
        "index": idx,
        "candidates": candidates,
        "pictures": pictures,
        "scores": measure(live) if live["ok"] else None,
        "receipt_sha256": digest(source),
        "notes": baseline.get("notes"),
        "git": baseline.get("git"),
        "diagnostic": layout.diagnose(
            dest, SNAP / "queries" / live["case"]["id"], live["commercial"]
        )
        if live["ok"]
        else None,
        "shared_hits": {
            k: len({h["asset"] for h in live[k]} & {h["asset"] for h in rows[idx][k]})
            for k in SPACES
        }
        if live["ok"]
        else None,
        "matching_hits": all(
            [h["asset"] for h in live[k]] == [h["asset"] for h in rows[idx][k]] for k in SPACES
        )
        if live["ok"]
        else None,
        **{
            k: live.get(k)
            for k in (
                "started",
                "counts",
                "ok",
                "cost",
                "usage",
                "background",
                "review",
                "art",
                "direction",
                "commercial",
                "identified",
                "error",
                "shots",
                "audit",
                "models",
            )
        },
    }


def evidence(runs, batches, *, snapshot=SNAP):
    images, held = [], {}

    def add(key, path, edge):
        if key not in held:
            held[key] = len(images)
            images.append(thumbnail(path, edge))
        return held[key]

    pairs = []
    index = SQLiteVectorIndex(snapshot)
    with index.connect() as db:
        supply = {}
        for space, category, assets, products in db.execute(
            "SELECT space, category, count(*), count(DISTINCT product_id) "
            "FROM media WHERE demo=0 GROUP BY space, category"
        ):
            supply.setdefault(category, {})[space] = {"assets": assets, "products": products}
        for left, right in zip(*batches, strict=True):
            case = left["case"]
            ident = case["id"]
            pair = {
                "id": ident,
                "category": case["category"],
                "channel": case["key"].split(":")[0],
                "image": add(case["sha256"], snapshot / "queries" / ident, 520),
                "sides": [],
            }
            for row, (root, arm, _) in zip((left, right), runs, strict=True):
                side = {
                    **measure(row),
                    "pixels": row.get("pixels"),
                    "identified": row.get("identified", "—"),
                    "error": row.get("error"),
                    "cost": row["cost"],
                    "warnings": row["warnings"],
                    "steps": row["steps"],
                    "review": row.get("review"),
                    "shots": [],
                }
                for space in SPACES:
                    items = []
                    for hit in row[space]:
                        asset = hit["asset"]
                        if asset not in held:
                            data = db.execute(
                                "SELECT jpeg FROM media WHERE id=? AND space=?", (asset, space)
                            ).fetchone()[0]
                            add(asset, io.BytesIO(data), 264)
                        items.append(
                            {"image": held[asset], "label": hit["category"], "score": hit["score"]}
                        )
                    side[space + "_hits"] = items
                if row["ok"]:
                    for view in VIEWS:
                        shot = row["shots"][view]
                        img = add(shot["sha256"], root / arm / ident / f"{view}.jpg", 520)
                        side["shots"].append(
                            {"image": img, "ad": shot["ad"], "cos": shot["cosine"]}
                        )
                pair["sides"].append(side)
            pairs.append(pair)
    return {"pairs": pairs, "images": images, "supply": supply}


def csv_export(path, batches, refs):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "category",
                "profile",
                "ok",
                "error",
                "identified",
                *PAIRED,
                "api_cny",
                "requests",
                "tokens",
                "subject_returned",
                "design_returned",
                *PIXEL_KEYS,
                "pixel_flags",
            ]
        )
        for pair in zip(*batches, strict=True):
            for row, ref in zip(pair, refs, strict=True):
                data = measure(row)
                writer.writerow(
                    [
                        row["case"]["id"],
                        row["case"]["category"],
                        ref,
                        row["ok"],
                        row.get("error"),
                        row.get("identified"),
                        *[data[k] for k in PAIRED],
                        row["cost"],
                        row["calls"],
                        row.get("tokens"),
                        len(row["subject"]),
                        len(row["design"]),
                        *[row.get("pixels", {}).get(k) for k in PIXEL_KEYS],
                        "|".join(row.get("pixels", {}).get("flags", [])),
                    ]
                )


def summary(runs, batches, refs):
    policy = read(HERE / "gates.json")
    manifests = [m for _, _, m in runs]
    overview = [summarize(batch) for batch in batches]
    paired = pair_delta(*batches)
    reasons = gates(*overview, paired, policy, [m["stamp"] for m in manifests])
    categories = sorted({r["case"]["category"] for r in batches[0]})
    return {
        "schema": 1,
        "profiles": list(refs),
        "manifests": manifests,
        "policy": policy,
        "evidence_sha256": [digest(folder / "complete.json") for folder, _, _ in runs],
        "scorer_sha256": digest(HERE / "metrics.py"),
        "overview": overview,
        "paired": paired,
        "reasons": reasons,
        "categories": {
            c: [summarize([r for r in group if r["case"]["category"] == c]) for group in batches]
            for c in categories
        },
        "errors": [
            [{"id": r["case"]["id"], "error": r["error"]} for r in group if not r["ok"]]
            for group in batches
        ],
    }


def render_html(payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        (HERE / "template.html")
        .read_text(encoding="utf-8")
        .replace("/*REPORT_JS*/", (HERE / "report.js").read_text(encoding="utf-8"))
        .replace("__EVAL_JSON__", data.replace("<", r"\u003c"))
    )


def compare_runs(before, after, out):
    refs = (before, after)
    dest = location(out)
    runs, batches = checked_pair(*refs)
    if dest.exists() and not (dest / "summary.json").is_file():
        raise ValueError("目标不是报告目录")
    if dest.exists() and read(dest / "summary.json")["profiles"] != list(refs):
        raise ValueError("报告编号已被其他对比使用")
    results = summary(runs, batches, refs)
    results["pixels"] = pixel_review(runs, batches)
    results["pixel_scorer_sha256"] = digest(Path(commercial.__file__))
    results["layout_scorer_sha256"] = digest(Path(layout.__file__))
    results["diagnostics"] = {"similar": layout.SIMILAR, "large": layout.LARGE}
    payload = {**results, **evidence(runs, batches)}
    results["supply"] = payload["supply"]
    if after in ("p20/hybrid", "p20-final/hybrid", "p20-isolated/hybrid"):
        payload["live"] = calibration(RUNS / "p20-live", batches[1], payload["images"])
    dest.mkdir(exist_ok=True)
    save(dest / "summary.json", results)
    csv_export(dest / "cases.csv", batches, refs)
    page = dest / "report.html"
    page.write_text(render_html(payload), encoding="utf-8")
    print(page)
    for name, row in zip(refs, results["overview"], strict=True):
        print(
            name,
            row["success"],
            "/",
            row["n"],
            {k: row[k] for k in (*PAIRED, "render_p95", "api_cny")},
        )
    print(" / ".join(results["reasons"]) or "回归检查通过")
    return not results["reasons"]
