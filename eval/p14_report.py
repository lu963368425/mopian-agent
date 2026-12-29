"""离线报告。保留配对证据和逐轮估算，不保存对话正文、底图、模型凭据。"""

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs/p14"
BASELINE = HERE / "baselines/p14-context.json"
KEYS = ("p13", "p14")


def paired(root):
    rows, traces = [], []
    for key in KEYS:
        examples = json.loads((root / f"{key}.json").read_text())
        trace = json.loads((root / f"{key}.series.json").read_text())
        if len({r["id"] for r in examples}) != 32 or len(examples) != 32 or len(trace) != 36:
            raise ValueError("样本不完整")
        rows.append(examples)
        traces.append(trace)
    pairs = []
    for a, b in zip(*rows, strict=True):
        if a["digest"] != b["digest"] or a["id"] != b["id"]:
            raise ValueError("输入或标注不同，拒绝出具报告")
        pair = {
            k: a[k]
            for k in ("id", "group", "depth", "digest", "question", "op", "expected", "total")
        }
        for key, row in zip(KEYS, (a, b)):
            pair[key] = {
                k: row[k] for k in ("tokens", "history", "done", "stale", "kept", "engine")
            }
        pairs.append(pair)
    series = []
    for i, (a, b) in enumerate(zip(*traces, strict=True), start=1):
        if not (a["turn"] == b["turn"] == i and a["question"] == b["question"]):
            raise ValueError("连续回放轮次不匹配")
        series.append(
            {
                "turn": i,
                **{
                    key: {k: r[k] for k in ("tokens", "history", "done")}
                    for key, r in zip(KEYS, (a, b))
                },
            }
        )
    return {"cases": pairs, "series": series}


def totals(data):
    result = {}
    for label, rows in (
        ("long", [p for p in data["cases"] if p["depth"] > 4]),
        ("short", [p for p in data["cases"] if p["depth"] == 4]),
        ("dialogue", data["series"]),
    ):
        result[label] = {"count": len(rows)}
        for key in KEYS:
            metrics = {k: sum(p[key][k] or 0 for p in rows) for k in ("history", "tokens", "done")}
            metrics["tested"] = sum(p[key]["done"] is not None for p in rows)
            if label != "dialogue":
                metrics.update(
                    kept=sum(p[key]["kept"] for p in rows),
                    total=sum(p["total"] for p in rows),
                    stale=sum(p[key]["stale"] for p in rows),
                    bge=sum(p[key]["engine"] == "bge" for p in rows),
                )
            result[label][key] = metrics
    return result


def export(data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    template = (HERE / "p14_report.html").read_text()
    page = template.replace(
        "__PAIRS__", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
    )
    (folder / "index.html").write_text(page)
    (folder / "summary.json").write_text(json.dumps(totals(data), indent=2) + "\n")
    with (folder / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "编号",
                "历史轮数",
                "场景",
                "版本",
                "输入估算",
                "历史估算",
                "保留",
                "约束数",
                "旧要求残留",
                "任务通过",
                "召回",
                "输入摘要 SHA-256",
            ]
        )
        for p in data["cases"]:
            for key in KEYS:
                stats = p[key]
                out.writerow(
                    [
                        p["id"],
                        p["depth"],
                        p["group"],
                        key,
                        stats["tokens"],
                        stats["history"],
                        stats["kept"],
                        p["total"],
                        stats["stale"],
                        stats["done"],
                        stats["engine"],
                        p["digest"],
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", action="store_true", help="直接用冻结数据恢复报告")
    parser.add_argument("--freeze", action="store_true", help="首次保存基线，已有基线不覆盖")
    args = parser.parse_args()
    payload = json.loads(BASELINE.read_text()) if args.baseline else paired(args.root)
    if args.freeze:
        with BASELINE.open("x") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
    export(payload, args.root / "report")
    print(json.dumps(totals(payload), ensure_ascii=False))
