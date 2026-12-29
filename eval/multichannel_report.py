"""Reverify both arms, then publish a self-contained, offline Top-5 comparison."""

import base64
import csv
import io
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageOps

from .blind import BlindHoldout, load_blind
from .contracts import verify_hits
from .multichannel import OUTPUT, identity
from .multichannel_preview import preview
from .suite import Holdout, SQLiteVectorIndex, digest, load_cases, products, read, save
from .trial import EXPANDED

ARMS = ("clip", "rrf")
SPACES = ("subject", "design")


def totals(row):
    truth = row["case"]["category"]
    result = {"identified": int(row["identified"] == truth)}
    for space in SPACES:
        hits = row[space]
        if len(hits) > 5:
            raise ValueError("超出 Top 5")
        result[space] = sum(h["category"] == truth for h in hits)
        result[space + "_missing"] = 5 - len(hits)
    return result


def overview(rows):
    matched = [totals(row) for row in rows]
    return {
        "count": len(rows),
        **{key: sum(m[key] for m in matched) for key in matched[0]},
        "median_tool_seconds": round(median(sum(r["steps"].values()) for r in rows), 3),
        "nonempty_ocr": sum(bool(r["ocr_terms"]) for r in rows),
    }


def thumbnail(data):
    with Image.open(io.BytesIO(data)) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        im.thumbnail((288, 288), Image.Resampling.LANCZOS)
        pic = Image.new("RGB", im.size, "white")
        pic.paste(im, mask=im.getchannel("A"))
    buf = io.BytesIO()
    pic.save(buf, "JPEG", quality=84, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def checked(cases, hold, metadata):
    stamp = identity()
    records = {}
    for arm in ARMS:
        folder = OUTPUT / arm
        manifest = read(folder / "manifest.json")
        if manifest["inputs"] != stamp:
            raise ValueError("图库或评估条件发生变化")
        rows = []
        for case in cases:
            ident = case["id"]
            path = folder / (ident + ".json")
            if (
                digest(path) != manifest["rows"][ident]
                or digest(EXPANDED / "queries" / ident) != case["sha256"]
            ):
                raise ValueError("结果或底图校验失败")
            row = read(path)
            if (
                row["case"] != case
                or not row["ok"]
                or (row["ocr_terms"] is None) != (arm == "clip")
            ):
                raise ValueError("结果未配对")
            for space in SPACES:
                if any(("rrf+" in h["encoder"]) != (arm == "rrf") for h in row[space]):
                    raise ValueError("检索编码器不符")
            verify_hits(row, hold, metadata)
            rows.append(row)
        records[arm] = rows
    return records


def build():
    index = SQLiteVectorIndex(EXPANDED)
    with index.connect() as db:
        metadata = {
            i: (s, k, c)
            for i, s, k, c in db.execute(
                "SELECT id,space,product_id,category FROM media WHERE demo=0"
            )
        }
    images = {}
    items = []
    summary = {}
    csv_rows = []
    for group, cases, factory in (("P", load_cases(), Holdout), ("B", load_blind(), BlindHoldout)):
        records = checked(cases, factory(index, products(index)), metadata)
        summary[group] = {arm: overview(rows) for arm, rows in records.items()}
        for n, case in enumerate(cases):
            ident = case["id"]
            images[ident] = thumbnail((EXPANDED / "queries" / ident).read_bytes())
            item = {"id": ident, "truth": case["category"]}
            for arm in ARMS:
                row = records[arm][n]
                result = totals(row)
                csv_rows.append(
                    {
                        "id": ident,
                        "group": group,
                        "label": item["truth"],
                        "arm": arm,
                        "predicted": row["identified"],
                        **result,
                        "ocr_terms": row["ocr_terms"],
                        "seconds": round(sum(row["steps"].values()), 4),
                    }
                )
                entry = {"label": row["identified"], "basis": row["basis"], "stats": result}
                for space in SPACES:
                    entry[space] = [
                        {
                            "id": h["asset"],
                            "label": h["category"],
                            "score": round(h["score"], 3),
                            "cos": round(h["clip_cosine"], 3),
                        }
                        for h in row[space]
                    ]
                item[arm] = entry
            items.append(item)
        for metric in ("identified", "subject", "design"):
            deltas = [
                (i["rrf"]["stats"][metric] - i["clip"]["stats"][metric])
                for i in items
                if i["id"][0] == group
            ]
            summary[group][metric + "_changes"] = {
                "up": sum(x > 0 for x in deltas),
                "down": sum(x < 0 for x in deltas),
            }
        for space in SPACES:
            identifiers = [
                tuple([h["asset"] for h in row[space]] for row in pair)
                for pair in zip(records["clip"], records["rrf"], strict=True)
            ]
            summary[group][space + "_changes"].update(
                first=sum(a[:1] != b[:1] for a, b in identifiers),
                membership=sum(set(a) != set(b) for a, b in identifiers),
                new_images=sum(len(set(b) - set(a)) for a, b in identifiers),
            )
    wanted = {h["id"] for i in items for arm in ARMS for space in SPACES for h in i[arm][space]}
    with index.connect() as db:
        for asset, blob in db.execute("SELECT id,jpeg FROM media WHERE demo=0 ORDER BY id"):
            if asset in wanted:
                images[asset] = thumbnail(blob)
    if not wanted.issubset(images):
        raise ValueError("缺少候选预览")
    with (OUTPUT / "cases.csv").open("w", encoding="utf-8-sig", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    save(OUTPUT / "summary.json", summary)
    data = json.dumps(
        {"summary": summary, "items": items, "images": images},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("multichannel.html").read_text()
    (OUTPUT / "report.html").write_text(template.replace("/*PAYLOAD*/", data))
    preview(OUTPUT / "preview.png", summary, items, images)
    declines = [
        i
        for i in items
        if any(i["rrf"]["stats"][space] < i["clip"]["stats"][space] for space in SPACES)
    ]
    if declines:
        preview(OUTPUT / "declines.png", summary, declines, images)
    print(summary)


if __name__ == "__main__":
    build()
