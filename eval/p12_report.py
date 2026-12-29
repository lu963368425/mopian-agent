"""P12 offline regression. Check both manifests, actual exports and the new team handoffs."""

import csv
import json
from collections import Counter
from pathlib import Path

from app.application.agents.specialists import TEAM

from .blind import load_blind
from .metrics import VIEWS, measure, pair_delta, summarize
from .p10 import verify_team, version
from .p10_report import arm_rows
from .p11_report import validate
from .suite import RUNS, SNAP, digest, load_cases, read, save

ARMS = (RUNS / "p11/p11", RUNS / "p12/p12")
OUT = RUNS / "p12/report"


def trail(row):
    verify_team(row)
    events = row["execution"]["delegations"]
    if (
        events[0]["tool"] != "inspect_product"
        or row["execution"]["tools"][-1] != "create_product_set"
    ):
        raise ValueError("不是从底图识别开始的完整套图任务")
    pending = set()
    shots = set()
    evaluated = set()
    repairs = []
    completed = set()
    baseline = {
        "inspect_product",
        "search_subjects",
        "search_designs",
        "analyze_references",
        "draft_copy",
        "verify_source",
        "plan_campaign",
        "edit_campaign",
        "selling_copy",
        "direct_shots",
        "review_campaign",
        "check_delivery",
    }
    for e in events:
        tool, shot = e["tool"], e["shot"]
        if (tool, shot) in completed:
            raise ValueError("重复委派")
        completed.add((tool, shot))
        if tool in ("compose_candidates", "compose_white"):
            if ("direct_shots", "") not in completed or (shot == "white") != (
                tool == "compose_white"
            ):
                raise ValueError("缺少分镜或使用错误的合成工具")
            if shot in shots:
                raise ValueError("重复合成")
            shots.add(shot)
        if tool == "evaluate_layout":
            if shot not in shots:
                raise ValueError("未合成先评审")
            evaluated.add(shot)
        if tool == "review_campaign" and (
            shots != set(VIEWS) or pending or evaluated != set(VIEWS) - {"white"}
        ):
            raise ValueError("合成或返工尚未完成")
        if e["status"] == "repair":
            if tool != "evaluate_layout":
                raise ValueError("无评审依据")
            pending.add(shot)
        if tool == "repair_layout":
            if shot not in pending or shot in repairs:
                raise ValueError("无依据或重复返工")
            pending.remove(shot)
            repairs.append(shot)
    if not baseline <= {tool for tool, _ in completed}:
        raise ValueError("缺少关键步骤")
    if pending or shots != set(VIEWS) or evaluated != set(VIEWS) - {"white"}:
        raise ValueError("缺少成图或未处理评审意见")
    return repairs


def compare(pair):
    (old, prev), (row, delivery) = pair
    case = row["case"]
    if prev["source"] != delivery["source"] or not all(delivery["checks"].values()):
        raise ValueError("原图核验失败 " + case["id"])
    validate(delivery["director"], delivery["selected_layouts"])
    fixes = trail(row)
    audit = row["execution"]
    same = sum(old["shots"][v]["sha256"] == row["shots"][v]["sha256"] for v in VIEWS)

    def ids(item, key):
        return [hit["asset"] for hit in item[key]]

    measures = measure(row)
    return {
        "id": case["id"],
        "category": case["category"],
        "identified": row["identified"],
        "before": old["identified"],
        "subject": measures["subject"],
        "design": measures["design"],
        "same_rank": all(ids(old, k) == ids(row, k) for k in ("subject", "design")),
        "seconds": row["elapsed"],
        "old_seconds": old["elapsed"],
        "same_images": same,
        "same_copy": prev["copy"] == delivery["copy"],
        "repairs": len(fixes),
        "steps": len(audit["delegations"]),
        **{a.role: audit["agents"][a.role]["steps"] for a in TEAM},
        "events": [
            [e["agent"], e["tool"], e["shot"], e["status"], e["elapsed_ms"]]
            for e in audit["delegations"]
        ],
    }


def summary(pairs, rows):
    arms = [[pair[i][0] for pair in pairs] for i in range(2)]
    return {
        "arms": [summarize(group) for group in arms],
        "changes": pair_delta(*arms),
        "steps": sum(r["steps"] for r in rows),
        "workers": {a.role: sum(r[a.role] for r in rows) for a in TEAM},
        "repaired_sets": sum(r["repairs"] > 0 for r in rows),
        "repairs": sum(r["repairs"] for r in rows),
        "routes": len({tuple(tuple(e[:3]) for e in r["events"]) for r in rows}),
        "same_images": sum(r["same_images"] for r in rows),
        "same_copy": sum(r["same_copy"] for r in rows),
        "same_rank": sum(r["same_rank"] for r in rows),
        "misses": {
            r["id"]: [r["category"], r["identified"]]
            for r in rows
            if r["category"] != r["identified"]
        },
        "roles_per_task": dict(Counter(sum(r[a.role] > 0 for a in TEAM) for r in rows)),
    }


def build(*, arms=ARMS, out=OUT, compare_row=compare, summarize_group=summary):
    before, current = (read(d / "inputs.json") for d in arms)
    if any(before[name] != current[name] for name in ("gallery", "suites", "prompt", "vectors")):
        raise ValueError("两组评估输入不一致")
    if version(arms[-1].name) != current["code"]:
        raise ValueError("当前评测版本与执行快照不同")
    cases = load_cases() + load_blind()
    for case in cases:
        if digest(SNAP / "queries" / case["id"]) != case["sha256"]:
            raise ValueError("评测底图与清单不一致")
    pairs = list(zip(*(arm_rows(folder, cases) for folder in arms), strict=True))
    rows = [compare_row(pair) for pair in pairs]
    groups = {}
    for key, prefix, n in (("all", "", 142), ("normal", "P", 100), ("blind", "B", 42)):
        indices = [i for i, r in enumerate(rows) if r["id"].startswith(prefix)]
        if len(indices) != n:
            raise ValueError("分组样本量异常")
        grouped = [rows[i] for i in indices]
        groups[key] = summarize_group([pairs[i] for i in indices], grouped)
        stats = groups[key]
        print(
            key,
            n,
            "steps",
            stats["steps"],
            "same_images",
            stats["same_images"],
            "errors",
            stats["misses"],
        )
    out.mkdir(exist_ok=True)
    save(out / "summary.json", groups)
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.DictWriter(
            f,
            fieldnames=[k for k in rows[0] if k not in {"events", "previous_events"}],
            extrasaction="ignore",
        )
        table.writeheader()
        table.writerows(rows)
    data = json.dumps(
        {
            "groups": groups,
            "rows": rows,
            "labels": {a.role: a.label for a in TEAM},
            "versions": [d.name for d in arms],
        },
        ensure_ascii=False,
        allow_nan=False,
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("p12_report.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("__REPORT__", data), encoding="utf-8")


if __name__ == "__main__":
    build()
