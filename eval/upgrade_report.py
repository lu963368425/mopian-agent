"""Build the local, self-contained P1/P2 comparison from paired measurements."""

import argparse
import base64
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from .performance_report import DEFAULT, require, summarize

HERE = Path(__file__).parent
BASELINE = HERE / "baselines/p1-p2.json"
PAGE = HERE.parent / "docs/p1-p2.html"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def campaigns(directory):
    reference = HERE / "runs/ad-verified"
    controls = [read(root / "manifest.json") for root in [reference, directory]]

    def inputs(data):
        return [
            data["prompt"],
            {k: v for k, v in data["stamp"].items() if not k.startswith("app/")},
        ]

    require(inputs(controls[0]) == inputs(controls[1]), "图库、案例库或提示不匹配")
    data = []
    gallery = []
    for n in range(1, 43):
        key = f"B{n:03d}"
        items = [r / key for r in [reference, directory]]
        old, new = [read(p / "result.json") for p in items]
        require(old["case"] == new["case"] and new["case"]["id"] == key, "商品编号不匹配")
        row = {"id": key, "category": new["case"]["category"]}
        for prefix, item, folder in zip(["before", "after"], [old, new], items, strict=True):
            require(item["ok"] and not item["calls"] and not item["tokens"], "离线成图失败")
            captured = read(folder / "marketing.json")
            require(
                len(captured["safety"]) == 4 and all(captured["safety"].values()),
                "商品一致性未通过",
            )
            shots = item["shots"]
            require(set(shots) == {"scene", "feature", "detail", "white"}, "缺少成图")
            for role, frame in shots.items():
                require(frame["sha256"] == digest(folder / (role + ".jpg")), "成图校验失败")
            row[prefix] = {
                "ad": statistics.mean(v["ad"] for v in shots.values() if v["ad"] is not None),
                "cos": statistics.mean(v["cosine"] for v in shots.values()),
            }
        review = captured.get("campaign", {})
        row["reflow"] = review.get("status", "no_review")
        row["attempts"] = review.get("attempts", [])
        target = review.get("target")
        if target and target in review.get("trial", {}):
            row["comparison"] = {
                "role": target,
                "start": review["before"][target],
                "last": review["trial"][target],
            }
        row["changed"] = [
            k for k in new["shots"] if new["shots"][k]["sha256"] != old["shots"][k]["sha256"]
        ]
        for k in row["changed"]:
            if k != "white":
                gallery.append((new["shots"][k]["ad"] - old["shots"][k]["ad"], key, k))
        data.append(row)
    previews = []
    if not gallery:
        # If the guardrail retained every export, show one matched file with both captions.
        example = next((row for row in data if len(row["attempts"]) == 2), data[0])
        key = example["id"]
        k = example.get("comparison", {}).get("role", "feature")
        previews.append(
            {
                "id": key,
                "role": k,
                "delta": 0.0,
                "frames": [
                    base64.b64encode((directory / key / (k + ".jpg")).read_bytes()).decode("ascii")
                ],
            }
        )
    else:
        ranked = sorted(gallery, reverse=True)
        for i in sorted({0, len(ranked) // 2, len(ranked) - 1}):
            diff, key, k = ranked[i]
            previews.append(
                {
                    "id": key,
                    "delta": round(diff, 4),
                    "role": k,
                    "frames": [
                        base64.b64encode((root / key / (k + ".jpg")).read_bytes()).decode("ascii")
                        for root in [reference, directory]
                    ],
                }
            )
    return {
        "rows": data,
        "gallery": previews,
        "control": [digest(r / "manifest.json") for r in (reference, directory)],
    }


def prepare(data):
    old = read(DEFAULT)
    current = data["performance"]
    for key in ("lease", "photo", "prompt", "system", "arch", "cpus", "python", "redis", "gallery"):
        require(old[key] == current[key], "基线不一致 " + key)
    require(data["baseline"] == digest(DEFAULT), "原始并发基线已改变")
    profiles = [summarize(run) for run in (old, current)]

    def schedule(report):
        return [
            (b["profile"], b["repeat"], b["workers"], len(b["samples"])) for b in report["batches"]
        ]

    require(schedule(old) == schedule(current), "批次顺序不一致")
    require(current["verification"] == old["verification"], "离线追踪核对不匹配")
    samples = [s for b in current["batches"] if b["profile"] == "set" for s in b["samples"]]
    require(
        not any(s["inference_fallbacks"] for s in samples)
        and all("plan" in s["decisions"] for s in samples),
        "规划或常驻模型未启用",
    )
    counts = current["inference"]["counters"]
    require(
        not counts.get("errors")
        and all(
            counts.get("loads_" + model) == 1
            for model in ("clip", "pair", "sig_text", "ocr", "design")
        ),
        "模型重复加载或推理异常",
    )
    hits = [v for s in samples for v in s["gallery_cache"]]
    require(len(hits) == 48, "缺少图库命中记录")
    control = data["regression"]
    require(
        len(control["records"]) == 142 and len({s["id"] for s in control["records"]}) == 142,
        "商品不完整",
    )
    for group, n in [("P", 100), ("B", 42)]:
        rows = [r for r in control["records"] if r["id"].startswith(group)]
        require(len(rows) == n, "回归分组不完整")
        for i, arm in enumerate(["before", "after"]):
            total = control["summary"][group][i]
            require(
                all(
                    total[k] == sum(r[arm][k] for r in rows)
                    for k in ("identified", "subject", "design")
                ),
                "累计指标不匹配",
            )
    require(
        len(data["policy"]) == 12 and all(r["after"] == r["target"] for r in data["policy"]),
        "策略实验不完整",
    )
    ads = data["ads"]["rows"]
    require(
        len(ads) == 42
        and [(r["id"], r["category"]) for r in ads]
        == [(r["id"], r["category"]) for r in control["records"] if r["id"].startswith("B")],
        "成图与回归集不匹配",
    )
    for row in ads:
        tries = row["attempts"]
        require(
            len(tries) == len({(a["role"], a["index"]) for a in tries}) <= 2
            and all(a["result"] == "retained" for a in tries[:-1]),
            "重排路径异常",
        )
    return {
        "profiles": profiles,
        "regression": control,
        "ads": data["ads"],
        "policy": data["policy"],
        "fault": [
            [
                run["takeover"]["claim_ms"],
                run["takeover"]["recovery_ms"],
                run["restart"]["reload_ms"],
            ]
            for run in (old, current)
        ],
        "inference": current["inference"],
        "gallery": [sum(col) for col in zip(*hits, strict=True)],
        "decisions": Counter(d for s in samples for d in s["decisions"]),
        "source": current["source_sha256"],
        "started": current["started"],
        "redis": current["redis"],
        "baseline": data["baseline"],
        "rounds": [
            [
                [b["profile"], b["workers"], b["repeat"], len(b["samples"]), b["seconds"]]
                for b in run["batches"]
            ]
            for run in (old, current)
        ],
    }


def render(data):
    payload = json.dumps(prepare(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        (HERE / "upgrade.html").read_text().replace("__RESULTS__", payload.replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=3, type=Path, metavar=("PERFORMANCE", "RESIDENT", "ADS"))
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=PAGE)
    args = parser.parse_args()
    if args.collect:
        perf, suite, ads = args.collect
        data = {
            "performance": read(perf / "performance.json"),
            "baseline": digest(DEFAULT),
            "regression": read(suite / "summary.json"),
            "policy": read(HERE / "runs/plan-probe.json"),
            "ads": campaigns(ads),
        }
        html = render(data)
        args.baseline.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
    else:
        html = render(read(args.baseline))
    args.output.write_text(html)
    print(args.output)
