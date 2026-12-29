"""从冻结记录生成 P7/P8 成对报告。无需联网，既有测试和文本续跑逐笔统计。"""

import base64
import json
from decimal import Decimal
from pathlib import Path

from app.application.design.ad_planning import MODEL_PREFIX

from .p8_live import CACHE, DEST, PINNED, PROOFS, REVIEW, SAMPLES
from .purchase_report import score_rows
from .suite import ROOT, digest, read, save

BASE = ROOT / "eval/baselines"
AUDITED = "独立模型评审完成"


def check(raw, ref, *, resumed):
    if (
        raw["id"] != ref
        or raw["category"] != SAMPLES[ref]
        or (raw["image_hash"], raw["clue_hash"]) != PINNED[ref]
        or (resumed and raw.get("reused_observation") != PROOFS[ref])
    ):
        raise ValueError("底图或画像不匹配")
    stages = (
        ["copy_angles", "copy_judge"] if resumed else ["copy_facts", "copy_angles", "copy_judge"]
    )
    calls = raw["calls"]
    if [v["operation"] for v in calls] != stages[: len(calls)] or any(v["images"] for v in calls):
        raise ValueError("额外模型调用或计费")
    if raw["panel"] == AUDITED and (len(calls) != len(stages) or any(v["error"] for v in calls)):
        raise ValueError("评审记录与模型用量不一致")
    if raw["choice"] and not any(
        v["voice"] == raw["choice"] and v["text"] == raw["copy"] for v in raw["candidates"]
    ):
        raise ValueError("胜出稿与候选不一致")


def observation(raw):
    p = raw["process"]
    eligible = bool(raw["lines"] and raw["panel"] == AUDITED)
    picked = raw["choice"].startswith(MODEL_PREFIX)
    if picked:
        origin = raw["choice"].removeprefix(MODEL_PREFIX)
        if not eligible or not any(
            v["angle"] == origin and any(v[k] == raw["copy"][k] for k in ("headline", "subtitle"))
            for v in raw["lines"]
        ):
            raise ValueError("找不到创作来源或未完成独立评审")
    return {
        "choice": raw["choice"],
        "copy": raw["copy"],
        "process": p,
        "review": raw["panel"],
        "lines": raw["lines"],
        "scores": score_rows(raw),
        "sent": len(raw["ballot"]),
        "finalists": sum(v["voice"].startswith(MODEL_PREFIX) for v in raw["candidates"]),
        "eligible": eligible,
        "model": picked,
        "edited": picked and raw["choice"] in raw["edits"],
    }


def aggregate(rows):
    return {
        "attempts": len(rows),
        "eligible": sum(r["eligible"] for r in rows),
        "selected": sum(r["model"] for r in rows),
        "edits": sum(r["edited"] for r in rows),
        "drafts": sum(len(r["lines"]) for r in rows),
        "passed": sum(r["process"]["passed"] for r in rows),
        "reviewed": sum(r["process"]["reviewed"] for r in rows),
        "finalists": sum(r["finalists"] for r in rows),
    }


def build():
    baseline = read(BASE / "p7-recheck.json")
    cases = []
    receipts = []
    pictures = {}
    for ref in SAMPLES:
        prev = next(item for item in baseline["new"] if item["id"] == ref)
        src = DEST / (ref + ".json")
        extra = REVIEW / (ref + ".json")
        photo = CACHE / (ref + ".png")
        if digest(src) != PROOFS[ref] or digest(photo) != PINNED[ref][0]:
            raise ValueError("验证记录已变更")
        first = read(src)
        check(first, ref, resumed=False)
        old = observation(first)
        latest = first
        runs = [src]
        if extra.is_file():
            latest = read(extra)
            check(latest, ref, resumed=True)
            if latest["process"]["seen"] != first["process"]["seen"]:
                raise ValueError("未复用原有取证记录")
            runs.append(extra)
        for path in runs:
            raw = read(path)
            receipts.append(
                {
                    "sample": ref,
                    "stage": path.parent.name,
                    "sha256": digest(path),
                    "prompts": raw["prompts"],
                    "calls": raw["calls"],
                }
            )
        if latest["fact"] != prev["fact"]:
            raise ValueError("对照主卖点不同")
        result = observation(latest)

        def grades(pair, result=result):
            return next((v["grades"] for v in result["scores"] if v["copy"] == pair), None)

        cases.append(
            {
                "id": ref,
                "category": SAMPLES[ref],
                "fact": latest["fact"],
                "before": {
                    "copy": prev["copy"],
                    "choice": prev["choice"],
                    "grades": grades(prev["copy"]),
                },
                "first": old,
                "after": {**result, "grades": grades(result["copy"])},
                "continued": len(runs) > 1
                and not any(c["operation"] == "copy_angles" for c in first["calls"]),
                "supplement": len(runs) > 1
                and any(c["operation"] == "copy_angles" for c in first["calls"]),
            }
        )
        pictures[ref] = "data:image/png;base64," + base64.b64encode(photo.read_bytes()).decode(
            "ascii"
        )
    calls = [c for r in receipts for c in r["calls"]]
    data = {
        "baseline": baseline["adoption"]["new"],
        "p7_hash": digest(BASE / "p7-recheck.json"),
        "initial": aggregate([c["first"] for c in cases]),
        "round": aggregate([c["first"] if c["supplement"] else c["after"] for c in cases]),
        "final": aggregate([c["after"] for c in cases]),
        "cases": cases,
        "receipts": receipts,
        "calls": len(calls),
        "success": sum(not c["error"] for c in calls),
        "tokens": sum(c["total_tokens"] or 0 for c in calls),
        "cost": str(sum(Decimal(c["cost_cny"] or "0") for c in calls)),
        "unpriced": sum(c["cost_cny"] is None for c in calls),
    }
    out = ROOT / "eval/runs/p8-report"
    out.mkdir(exist_ok=True)
    template = Path(__file__).with_name("p8_report.html").read_text()
    payload = json.dumps({**data, "pictures": pictures}, ensure_ascii=False).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("__P8__", payload), encoding="utf-8")
    save(out / "summary.json", data)
    print({key: v for key, v in data.items() if key not in ("cases", "receipts")})


if __name__ == "__main__":
    build()
