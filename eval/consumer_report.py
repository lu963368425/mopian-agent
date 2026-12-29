"""将离线成图、三款真实模型日志与模拟偏好复排分开展示。运行时不触发模型调用。"""

import argparse
from decimal import Decimal
from pathlib import Path

from app.application.evaluation.copy_panel import panel
from app.domain.design.models import SellingReport

from .suite import RUNS, read, save


def feedback(rows):
    # 探针只对通过硬性核验的候选重排。未使用真实用户账号或历史数据。
    totals = {"eligible": 0, "changed": 0}
    for row in rows:
        report = SellingReport.model_validate(row["new"]["selling"])
        if report.voice_locked or len(report.voices) < 2:
            continue
        original = report.voices[0].voice
        eligible = {v.voice: v for v in report.voices}
        panel(report, eligible, None, {original: -2})
        selected = min(
            eligible.values(),
            key=lambda v: (-sum(v.scores.values()), len(v.text.headline), v.text.headline),
        )
        totals["eligible"] += 1
        totals["changed"] += int(selected.voice != original)
    return totals


def build(folder, live_dir):
    data = read(folder / "comparison.json")
    if data["base"] != "p5-evidence" or len(data["rows"]) != 42:
        raise ValueError("需使用与 P5 同一批 42 款")
    by_id = {p["id"]: p for p in data["rows"]}
    cases = []
    calls = []
    for path in sorted(live_dir.glob("B*.json")):
        case = read(path)
        if case["category"] != by_id[case["id"]]["category"] or case["id"] != path.stem:
            raise ValueError("样本不对应")
        cases.append(
            {
                k: case[k]
                for k in (
                    "id",
                    "category",
                    "draft_status",
                    "eligible_visual",
                    "panel",
                    "choice",
                    "copy",
                )
            }
        )
        calls.extend(case["calls"])
    if len(cases) != 3 or any(
        c["operation"] not in {"copywriting", "copy_judge"} or c["images"] for c in calls
    ):
        raise ValueError("需要本次三款独立验证的调用记录")
    live = {
        "cases": cases,
        "cost": str(sum(Decimal(c["cost_cny"]) for c in calls))
        if all(c["cost_cny"] is not None for c in calls)
        else None,
        "tokens": sum(c["total_tokens"] or 0 for c in calls),
        "calls": len(calls),
        "successful": sum(not c["error"] for c in calls),
    }
    compact = {
        "summary": data["summary"],
        "feedback": feedback(data["rows"]),
        "live": live,
        "rows": [
            {
                "id": p["id"],
                "category": p["category"],
                "delta": p["delta"],
                **{side: p[side]["frames"]["feature"]["text"] for side in ("old", "new")},
            }
            for p in data["rows"]
        ],
    }
    import json

    page = Path(__file__).with_suffix(".html").read_text("utf8")
    (folder / "summary.html").write_text(
        page.replace(
            "__DATA__",
            json.dumps(compact, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"),
        ),
        "utf8",
    )
    save(folder / "supplement.json", {"live": live, "feedback": compact["feedback"]})
    print(compact["feedback"], live["tokens"], live["cost"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=["p6-consumer", "p6-product"])
    args = cli.parse_args()
    build(RUNS / args.name, RUNS / "p6-live")
