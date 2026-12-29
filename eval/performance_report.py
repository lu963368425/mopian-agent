"""Build a portable P0 report using only sanitized measurements and a frozen cost receipt."""

import argparse
import base64
import json
import math
import statistics
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "baselines/p0-performance.json"
STEPS = (
    "inspect_product",
    "search_subjects",
    "search_designs",
    "analyze_references",
    "create_product_set",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def percentile(values, p):
    """Nearest rank, including the slowest item for a sample smaller than 20 at p95."""
    return sorted(values)[math.ceil(len(values) * p) - 1]


def cost_receipt(row):
    calls = row["calls"]
    require(
        row["ok"]
        and calls
        and all(
            c["cost_cny"] is not None
            and not c["error"]
            and (c["images"] or c["total_tokens"] is not None)
            for c in calls
        ),
        "历史样本不完整，不能将未知费用当作零",
    )
    total = sum(Decimal(c["cost_cny"]) for c in calls)
    tokens = sum(c["total_tokens"] or 0 for c in calls)
    require(total == Decimal(row["cost"]) and tokens == row["tokens"], "分项用量与回执不符")
    return {
        "cost": str(total),
        "tokens": tokens,
        "calls": calls,
        "seconds": row["elapsed"],
        "case": row["case"]["id"],
        "models": row["models"],
        "git": row["git"],
        "date": row["started"][:10],
        "images": sum(c["images"] for c in calls),
    }


def validate_delivery(s):
    require(
        s["jpg"] == 4
        and sorted(s["composed"]) == ["detail", "feature", "scene", "white"]
        and all("tool." + k in s["tools"] for k in STEPS),
        "四图或工具链不完整",
    )
    require(s["download_ms"] >= 0, "下载耗时异常")


def stats(batches):
    samples = [s for b in batches for s in b["samples"]]
    times = [s["total_ms"] for s in samples]

    def mean(key):
        return statistics.fmean(s[key] for s in samples)

    result = {
        "count": len(samples),
        "per_min": 60 * len(samples) / sum(b["seconds"] for b in batches),
        "ms": statistics.fmean(times),
        "p50": percentile(times, 0.50),
        "p95": percentile(times, 0.95),
        "submit": mean("submit_ms"),
        "age": mean("age_ms"),
        "execution": mean("execute_ms"),
    }
    if batches[0]["profile"] == "set":
        result["steps"] = {
            k: statistics.fmean(s["tools"]["tool." + k] for s in samples) for k in STEPS
        }
        result["download"] = mean("download_ms")
    return result


def summarize(report):
    require(report.get("finished") and report["schema"] == 1, "评测未完成")
    grouped = defaultdict(list)
    rounds = set()
    for b in report["batches"]:
        key = b["profile"], b["workers"]
        samples = b["samples"]
        require(b["seconds"] > 0 and b["pending"] == 0 and samples, "批次未排空")
        require(
            abs(1000 * b["seconds"] - max(s["total_ms"] + s["offset_ms"] for s in samples)) < 0.1,
            "批次耗时不符",
        )
        for s in samples:
            require(
                s["attempt"] == 1
                and s["total_ms"] > 0
                and s["execute_ms"] >= 0
                and not s["requests"]
                and not s["tokens"],
                "发现重试、计费调用或计时异常",
            )
            if b["profile"] == "set":
                validate_delivery(s)
        grouped[key].append(b)
        rounds.add(b["repeat"])
    require(
        rounds and set(grouped) == {(p, w) for p in ("set", "chat") for w in (1, 2, 4)},
        "缺少并发对照组",
    )
    for p in ("set", "chat"):
        sizes = set()
        for w in (1, 2, 4):
            rows = grouped[p, w]
            require(
                sorted(b["repeat"] for b in rows) == list(range(1, len(rounds) + 1)),
                "轮次缺失或重复",
            )
            sizes.update(len(b["samples"]) for b in rows)
        require(len(sizes) == 1, "批次大小不一致")
    crash, restart = report["takeover"], report["restart"]
    require(
        crash["pending_before"] == 1
        and crash["pending_after"] == restart["pending_after"] == 0
        and crash["sample"]["attempt"] == 2
        and restart["sample"]["attempt"] == 1
        and 0 < crash["claim_ms"] <= crash["recovery_ms"]
        and restart["same_message"]
        and crash["counts"]
        == {k: 1 for k in [*("tool." + name for name in STEPS[:-1]), "design.direct_shots"]},
        "恢复证据不完整",
    )
    validate_delivery(crash["sample"])
    proof = report["verification"]
    expected = 1 + sum(len(b["samples"]) for b in report["batches"] if b["profile"] == "set")
    require(
        proof["deliveries"]
        == proof["distinct_traces"]
        == sum(proof["sample_histogram"].values())
        == expected
        and proof["model_calls"]
        == crash["sample"]["requests"]
        == restart["sample"]["requests"]
        == 0
        and all(
            proof["observed"][key] == expected
            for key in (
                "tool.search_subjects",
                "tool.search_designs",
                "tool.analyze_references",
                "design.direct_shots",
            )
        ),
        "发布作品和追踪数据不匹配",
    )
    return {p: {w: stats(grouped[p, w]) for w in (1, 2, 4)} for p in ("set", "chat")}


def render(path):
    report = json.loads(path.read_text())
    summary = summarize(report)
    receipt = cost_receipt(json.loads((HERE / "baselines/p20-live.json").read_text()))
    obj = {"report": report, "summary": summary, "receipt": receipt}
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    diagram = base64.b64encode((HERE.parent / "docs/system.svg").read_bytes()).decode("ascii")
    template = (HERE / "performance.html").read_text()
    require(
        template.count('"__P0_MEASUREMENTS__"') == template.count("<!--SYSTEM-->") == 1,
        "模板标记缺失",
    )
    return template.replace("<!--SYSTEM-->", diagram).replace('"__P0_MEASUREMENTS__"', data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.input.with_name("report.html")
    require(
        out.suffix == ".html" and out.resolve() != (HERE / "performance.html").resolve(),
        "需要独立的 HTML 输出路径",
    )
    out.write_text(render(args.input))
    print(out)


if __name__ == "__main__":
    main()
