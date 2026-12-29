"""验证调用凭据的脱敏摘要，生成独立 HTML、CSV 和可复算基线。无网络调用。"""

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from eval.p14_live import MODEL, OUTPUT, cases
from eval.p14_report import KEYS

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "baselines/p14-flash.json"
FEE = {"offpeak": ("0.02", "1", "4"), "peak": ("0.04", "2", "8")}


def load_run(root):
    def lines(name):
        return [json.loads(s) for s in (root / (name + ".jsonl")).read_text().splitlines()]

    results = lines("results")
    for attempt, receipt, row in zip(lines("attempts"), lines("receipts"), results, strict=True):
        if not attempt.items() <= receipt.items() or not receipt.items() <= row.items():
            raise ValueError("调用与回执不一致")
    [check] = lines("check")
    return {"check": check, "rows": results, "rates": FEE}


def cost(row, rates, *, cold=False):
    hit, miss, output = map(Decimal, rates[row["rate"]])
    cached = 0 if cold else row["cached_tokens"]
    return (
        cached * hit + (row["input_tokens"] - cached) * miss + row["output_tokens"] * output
    ) / 1_000_000


def validate(data):
    rows, check = data["rows"], data["check"]
    if len(rows) != 136 or len(rows) != check["calls"] or len({r["receipt"] for r in rows}) != 136:
        raise ValueError("回执缺失或重复")
    tasks = list(cases())
    for i, row in enumerate(rows):
        case = tasks[i // 2]
        if (
            row["seq"] != i + 1
            or row["arm"] != KEYS[(i // 2 + i % 2) % 2]
            or row["model"] != MODEL
            or any(
                row[k] != case[k]
                for k in ("suite", "id", "depth", "group", "digest", "op", "expected")
            )
        ):
            raise ValueError("样本或模型不匹配")
        if (
            any(
                type(row[k]) is not int or row[k] < 0
                for k in ("cached_tokens", "input_tokens", "output_tokens", "total_tokens")
            )
            or row["cached_tokens"] > row["input_tokens"]
            or row["input_tokens"] + row["output_tokens"] != row["total_tokens"]
            or cost(row, data["rates"]) != Decimal(row["cost"])
        ):
            raise ValueError("用量或费用无法复算")
        if (row["done"] is None) != (case["op"] == "discuss") or (
            row["done"] and row["http"] != 200
        ):
            raise ValueError("任务评分异常")
        if case["suite"] != "series" and (
            len(case["atoms"]) != row["total"]
            or len(row["present"]) != row["total"]
            or row["kept"] != max(0, sum(row["present"]) - int(row["stale"]))
        ):
            raise ValueError("约束计数错误")
    if sum(Decimal(row["cost"]) for row in rows) != Decimal(check["estimate"]):
        raise ValueError("总费用异常")


def stats(rows, rates):
    def add(key):
        return sum(r.get(key, 0) or 0 for r in rows)

    measured = sum(row["done"] is not None for row in rows)
    completed = add("done")
    return {
        "requests": len(rows),
        **{
            k: add(k)
            for k in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "cached_tokens",
                "kept",
                "total",
                "stale",
            )
        },
        "tested": measured,
        "completed": completed,
        "discussion": sum(r["op"] == "discuss" for r in rows),
        "discussion_show": sum(
            r["op"] == "discuss" and r["tools"] == ["show_product_image"] and r["http"] == 200
            for r in rows
        ),
        "retention": round(add("kept") / add("total"), 6) if add("total") else None,
        "completion": round(completed / measured, 6) if measured else None,
        "cost_cny": str(sum(cost(row, rates) for row in rows)),
        "no_cache_cny": str(sum(cost(row, rates, cold=True) for row in rows)),
        "bge": sum(r.get("engine") == "bge" for r in rows),
        "truncated": sum(r["finish"] == "length" for r in rows),
        "failed_http": sum(r["http"] != 200 for r in rows),
    }


def summary(data):
    validate(data)
    rows = data["rows"]
    groups = {
        name: [
            r
            for r in rows
            if name == "all" or r["suite"] == name or (name == "fixed" and r["suite"] != "series")
        ]
        for name in ("all", "fixed", "long", "short", "series")
    }
    return {
        "check": data["check"],
        "rates": data["rates"],
        **{
            name: {a: stats([r for r in group if r["arm"] == a], data["rates"]) for a in KEYS}
            for name, group in groups.items()
        },
    }


def export(data, folder):
    report = summary(data)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    rows = data["rows"]
    with (folder / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "顺序",
                "样本",
                "版本",
                "场景",
                "轮数",
                "模型",
                "时间",
                "输入",
                "缓存命中",
                "缓存未命中",
                "输出",
                "总 Token",
                "费率",
                "分摊费用（元）",
                "保留",
                "约束数",
                "旧要求残留",
                "目标",
                "结果",
                "完成",
                "结束原因",
                "模型毫秒",
                "回执 SHA-256",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["seq"],
                    r["id"],
                    r["arm"],
                    r["group"],
                    r["depth"],
                    r["model"],
                    r["start"],
                    r["input_tokens"],
                    r["cached_tokens"],
                    r["input_tokens"] - r["cached_tokens"],
                    r["output_tokens"],
                    r["total_tokens"],
                    r["rate"],
                    r["cost"],
                    r.get("kept"),
                    r.get("total"),
                    r.get("stale"),
                    r["expected"],
                    "误调看图"
                    if r["op"] == "discuss" and r["tools"] == ["show_product_image"]
                    else r["actual"],
                    r["done"],
                    r["finish"],
                    r["ms"],
                    r["receipt"],
                ]
            )
    # 演示页只包含显示需要的字段，避免传播请求及回执指纹。
    display = [
        {k: v for k, v in r.items() if k not in ("request", "digest", "receipt")} for r in rows
    ]
    body = {"report": report, "rows": display, "queries": {c["id"]: c["query"] for c in cases()}}
    page = (
        (HERE / "p14_live_report.html")
        .read_text()
        .replace("__DATA__", json.dumps(body, ensure_ascii=False).replace("<", r"\u003c"))
    )
    (folder / "index.html").write_text(page)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    data = json.loads(SNAPSHOT.read_text()) if args.baseline else load_run(args.root)
    result = export(data, args.root / "report")
    if args.freeze:
        with SNAPSHOT.open("x") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
    print(json.dumps(result, ensure_ascii=False))
