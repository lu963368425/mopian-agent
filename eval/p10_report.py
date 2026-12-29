"""生成离线可携的回归报告，用成品文件验证每一个配对结果。"""

import base64
import csv
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

from .blind import load_blind
from .metrics import VIEWS, measure, summarize
from .p9_live import PROMPT, SOURCE
from .suite import RUNS, digest, load_cases, read, save

ROOT = RUNS / "p10"
OUT = ROOT / "report"
ARMS = ("p9", "p10")


def normalize(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def data_uri(p):
    return (
        "data:image/"
        + ("png" if p.suffix == ".png" else "jpeg")
        + ";base64,"
        + base64.b64encode(p.read_bytes()).decode()
    )


def creative_stats(products):
    counts = Counter(
        normalize(text["headline"])
        for record in products
        for text in record["copy"].values()
        if text and text["headline"]
    )
    return {
        "titles": counts.total(),
        "distinct": len(counts),
        "repeated": counts.total() - len(counts),
        "repeat_rate": (counts.total() - len(counts)) / counts.total(),
        "verified": sum(all(d["checks"].values()) for d in products),
        "feature_count": sum(bool(d["copy"].get("feature")) for d in products),
        "common": counts.most_common(5),
    }


def arm_rows(folder, cases):
    manifest = read(folder / "manifest.json")
    if set(manifest) != {c["id"] for c in cases}:
        raise ValueError("样本编号不全")
    for case in cases:
        code = case["id"]
        path = folder / code
        for f in ("result.json", "delivery.json"):
            if digest(path / f) != manifest[code][f]:
                raise ValueError("记录校验失败 " + code)
        item = read(path / "result.json")
        delivery = read(path / "delivery.json")
        if (
            not item["ok"]
            or item["case"] != case
            or item["calls"]
            or set(delivery["checks"]) != set(VIEWS)
            or set(delivery["copy"]) != set(VIEWS)
        ):
            raise ValueError("样本交付不完整 " + code)
        for view in VIEWS:
            picture = path / (view + ".jpg")
            if digest(picture) != item["shots"][view]["sha256"]:
                raise ValueError("交付文件已变化 " + code)
            with Image.open(picture) as img:
                if img.size != (1600, 1600):
                    raise ValueError("尺寸异常")
        yield item, delivery


def live_result(folder):
    trial, plan, trace = [read(folder / (name + ".json")) for name in ("trial", "plan", "trace")]
    calls = read(folder / "attempts.json")
    if (
        trial["sha256"] != SOURCE
        or trial["prompt"] != PROMPT
        or calls["image"] > 1
        or calls["chat"] > 7
        or calls["reference"] > 8
        or set(plan["checks"]) != set(VIEWS)
    ):
        raise ValueError("实测条件不一致")
    audit = trace["execution"]
    sale = plan["marketing"]["selling"]
    creative = plan["creative"]
    art = plan["references"]["art"]
    return {
        "category": trial["category"],
        "elapsed": trial["elapsed"],
        "votes": trial["support"],
        "selection": trace["selection"],
        "source": plan["source"]["upload_sha256"],
        "steps": [
            [e["label"], e["elapsed_ms"] / 1000]
            for e in trace["events"]
            if e["type"] == "TOOL_CALL_RESULT"
        ],
        "cost": float(audit["cost_cny"]),
        "unpriced": audit["unpriced"],
        "busy": sum(c["http_status"] == 429 for c in audit["calls"]),
        "enhance": plan["profile"]["enhancement"],
        "layout": art["source"],
        "story": creative["source"],
        "fill": creative["story"].get("recovered_roles", []),
        "frames": [
            [role, creative["story"][role]["anchor"], creative["story"][role]["flow"]]
            for role in ("scene", "feature", "detail")
        ],
        "choice": sale["choice"],
        "reviewer": sale["reviewer"],
        "process": sale["process"],
        "facts": sale["facts"],
        "calls": calls,
        "copy": {s["kind"]: s["text"] for s in plan["shots"]},
        "background": plan["background"],
        "review": plan["review"]["summary"],
        "checks": {k: c["source_match"] for k, c in plan["checks"].items()},
        "references": len(list(folder.glob("reference-*.jpg"))),
    }


def build():
    cases = load_cases() + load_blind()
    folders = [ROOT / a for a in ARMS]
    sources = [read(p / "inputs.json") for p in folders]
    if any(sources[0][k] != sources[1][k] for k in ("gallery", "suites", "prompt", "vectors")):
        raise ValueError("配对输入不一致")
    pairs = list(zip(*(arm_rows(f, cases) for f in folders), strict=True))
    if any(a[1]["source"] != b[1]["source"] for a, b in pairs):
        raise ValueError("任务底图发生改变")
    stats = {}
    rows = []
    csv_rows = []
    for tag in ("P", "B"):
        group = [pair for pair in pairs if pair[0][0]["case"]["id"].startswith(tag)]
        stats[tag] = []
        for side in range(2):
            samples = [p[side][0] for p in group]
            copy = creative_stats([p[side][1] for p in group])
            stats[tag].append({**summarize(samples), **copy})
        for pair in group:
            case = pair[0][0]["case"]
            code = case["id"]
            changes = [k for k in VIEWS if pair[0][1]["copy"][k] != pair[1][1]["copy"][k]]
            details = []
            for arm, (row, d) in zip(ARMS, pair, strict=True):
                stats_row = measure(row)
                details.append(
                    {
                        "identified": row["identified"],
                        "copy": d["copy"],
                        "facts": d["facts"],
                        "choice": d["choice"],
                        "images": {
                            v: data_uri(ROOT / arm / code / (v + "-small.jpg")) for v in VIEWS
                        },
                        "values": stats_row,
                    }
                )
                csv_rows.append(
                    [
                        code,
                        case["category"],
                        arm,
                        row["identified"],
                        *stats_row.values(),
                        *[
                            " / ".join((t["headline"], t["subtitle"]))
                            if (t := d["copy"][v])
                            else ""
                            for v in VIEWS
                        ],
                    ]
                )
            rows.append({"id": code, "cat": case["category"], "changed": changes, "sides": details})
    live = [RUNS / "p9" / "after", ROOT / "live"]
    models = [live_result(f) for f in live]
    if any(models[0][k] != models[1][k] for k in ("source", "selection")):
        raise ValueError("实测商品或模型不同")
    with Image.open(live[0] / "white.jpg") as a, Image.open(live[1] / "white.jpg") as b:
        same = a.convert("RGB").tobytes() == b.convert("RGB").tobytes()
    summary = {
        "stats": stats,
        "changed": {
            t: sum(bool(r["changed"]) for r in rows if r["id"][0] == t) for t in ("P", "B")
        },
        "models": models,
        "whiteEqual": same,
        "checks": read(ROOT / "checks.json"),
    }
    OUT.mkdir(exist_ok=True)
    save(OUT / "summary.json", summary)
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["编号", "标注", "版本", "识别", *rows[0]["sides"][0]["values"].keys(), *VIEWS]
        )
        writer.writerows(csv_rows)
    with ZipFile(OUT / "lipstick.zip", "w", compression=ZIP_STORED) as z:
        for label, folder in zip(ARMS, live, strict=True):
            for role in VIEWS:
                z.write(folder / (role + ".jpg"), label + "/" + role + ".jpg")
    for folder, model in zip(live, models, strict=True):
        model["images"] = {k: data_uri(folder / (k + ".jpg")) for k in VIEWS}
        model["refs"] = [data_uri(p) for p in sorted(folder.glob("reference-*.jpg"))]
    data = {**summary, "rows": rows, "prompt": PROMPT, "photo": data_uri(live[0] / "cutout.png")}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (OUT / "index.html").write_text(
        template.replace(
            "/*DATA*/",
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        ),
        encoding="utf-8",
    )
    print(
        {
            t: [
                {
                    k: round(m[k], 4)
                    for k in (
                        "identified",
                        "subject",
                        "design",
                        "aesthetic",
                        "consistency",
                        "elapsed_p50",
                        "titles",
                        "distinct",
                        "repeat_rate",
                        "verified",
                    )
                }
                for m in stats[t]
            ]
            for t in stats
        }
    )
    print(summary["changed"], "白底是否逐像素一致", same)


if __name__ == "__main__":
    build()
