"""P7 的配对盲测与回归摘要。仅使用已落盘的盲测成品和已授权试验记录。"""

import argparse
import base64
import json
import re
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from secrets import SystemRandom

from .creative_report import compare
from .p7_live import PINNED
from .suite import RUNS, digest, read, save

AXES = ("buy", "proof", "voice")
BASE = RUNS / "p6-consumer"
FOLDER = RUNS / "p7-final"
RNG = SystemRandom()


def revision(row):
    a, b = (row[v]["frames"]["feature"] for v in ("old", "new"))
    return a["text"] != b["text"] and a["hash"] != b["hash"]


def survey(data):
    pairs = {
        row["id"]: [row[side]["frames"]["feature"]["hash"] for side in ("old", "new")]
        for row in data["rows"]
        if revision(row)
    }
    white = {r["id"]: r["new"]["frames"]["white"]["hash"] for r in data["rows"] if r["id"] in pairs}
    batch = sha256(
        json.dumps([data["base"], data["run"], pairs, white, AXES], sort_keys=True).encode()
    ).hexdigest()
    return batch, pairs


def tally(data, ballots):
    batch, pairs = survey(data)
    counts = {a: Counter() for a in AXES}
    judges = set()
    for b in ballots:
        if (
            not isinstance(b, dict)
            or set(b) != {"session", "batch", "items"}
            or b["batch"] != batch
        ):
            raise ValueError("问卷批次不符")
        user = b["session"]
        if not isinstance(user, str) or not re.fullmatch("[a-f0-9]{32}", user) or user in judges:
            raise ValueError("匿名问卷重复或标识无效")
        judges.add(user)
        items = b["items"]
        if not isinstance(items, list) or not items or len(items) > len(pairs):
            raise ValueError("答卷为空或条目过多")
        seen = set()
        for v in items:
            if not isinstance(v, dict) or set(v) != {"id", "order", "answers"}:
                raise ValueError("问卷格式异常")
            key = v["id"]
            if (
                not isinstance(key, str)
                or key in seen
                or key not in pairs
                or v["order"] not in (pairs[key], pairs[key][::-1])
            ):
                raise ValueError("重复、未改稿或图片不匹配")
            seen.add(key)
            if not isinstance(v["answers"], dict) or set(v["answers"]) != set(AXES):
                raise ValueError("维度不完整")
            for axis, pick in v["answers"].items():
                if pick not in ("A", "B", "tie", "neither"):
                    raise ValueError("无效选项")
                if pick in ("A", "B"):
                    pick = "new" if v["order"][int(pick == "B")] == pairs[key][1] else "old"
                counts[axis][pick] += 1
    return {
        "sessions": len(judges),
        "pairs": len(pairs),
        "responses": sum(counts["buy"].values()),
        "axes": counts,
    }


def score_rows(row):
    """还原 P7 本轮的匿名审稿分，避免跨版本混用加权分数。"""
    if row["panel"] != "独立模型评审完成":
        return []
    result = []
    for draft in row["candidates"]:
        grades = []
        for label, weight in (("辨识度", 2), ("购买理由", 3), ("自然度", 2)):
            score = draft["scores"][label]
            if type(score) is not int or score % weight or not 0 <= score <= 3 * weight:
                raise ValueError("评审分值超界")
            grades.append(score // weight)
        result.append(
            {
                "copy": draft["text"],
                "choice": draft["voice"],
                "grades": grades,
                "total": sum(draft["scores"].values()),
            }
        )
    return result


def adoption(rows):
    """仅纳入视觉确实返回候选且独立审稿完成的商品。请求失败单列。"""
    eligible = [r for r in rows if r["returned"] and r["reviewed"]]
    chosen = sum(r["model"] for r in eligible)
    return {
        "attempts": len(rows),
        "returned": sum(r["returned"] for r in rows),
        "reviewed": sum(r["reviewed"] for r in rows),
        "eligible": len(eligible),
        "selected": chosen,
        "rate": chosen / len(eligible) if eligible else None,
    }


def pilot(folder):
    if not folder.is_dir():
        return None
    records = []
    for name, (image, _) in PINNED.items():
        path = folder / (name + ".json")
        if not path.is_file():
            continue
        row = read(path)
        previous = read(RUNS / "p6-live" / (name + ".json"))
        if (
            row["id"] != name
            or previous["id"] != name
            or row["category"] != previous["category"]
            or row["fact"] != previous["fact"]
            or row["image_hash"] != image
        ):
            raise ValueError("模型样品不匹配")
        records.append((row, previous))

    def record(row):
        choice = row["choice"]
        ok = row["panel"] == "独立模型评审完成"
        model = ok and choice.startswith("视觉创作")
        if choice and not any(
            v["voice"] == choice and v["text"] == row["copy"] for v in row["candidates"]
        ):
            raise ValueError("选稿记录不匹配")
        ops = [c["operation"] for c in row["calls"]]
        if (
            len(ops) != len(set(ops))
            or set(ops) - {"copywriting", "copy_judge"}
            or any(c["images"] for c in row["calls"])
        ):
            raise ValueError("额外调用")
        calls = {c["operation"]: c for c in row["calls"]}
        writer = calls.get("copywriting")
        reviewed = ok and "copy_judge" in calls and not calls["copy_judge"]["error"]
        # P6 只保留了创作结果状态，没有原始短句。
        returned = bool(
            writer
            and not writer["error"]
            and (
                row["lines"] if "lines" in row else row["draft_status"] in ("已返回", "候选未通过")
            )
        )
        if model and not (returned and reviewed):
            raise ValueError("视觉入选缺少成功的创作或评审记录")
        return {
            "returned": returned,
            "reviewed": reviewed,
            "status": writer["http_status"] if writer else None,
            "business_code": writer.get("business_code", "") if writer else "",
            "transport_ok": bool(writer and not writer["error"]),
            "writing": (
                "已响应，未解析出候选"
                if writer and not writer["error"] and row["draft_status"] == "请求失败"
                else row["draft_status"]
            ),
            "id": row["id"],
            "category": row["category"],
            "accepted": row["eligible_visual"],
            "finalists": sum(v["voice"].startswith("视觉创作") for v in row["candidates"]),
            "model": model,
            "edited": model and choice in row.get("edits", {}),
            "choice": choice,
            "checked": row.get("checks", {}),
            "review": row["panel"],
            "copy": row["copy"],
        }

    calls = [c for row, _ in records for c in row["calls"]]
    old = [record(p) for _, p in records]
    new = [record(r) for r, _ in records]
    for current, (row, _) in zip(new, records, strict=True):
        current["scores"] = score_rows(row)
        current["fact"] = row["fact"]
        current["lines"] = row.get("lines", [])
        current["verified"] = row.get("verified", [])
    known = [Decimal(c["cost_cny"]) for c in calls if c["cost_cny"] is not None]
    return {
        "old": old,
        "new": new,
        "adoption": {"old": adoption(old), "new": adoption(new)},
        "known_cost": str(sum(known)) if known else None,
        "unpriced": len(calls) - len(known),
        "missing_usage": sum(c["total_tokens"] is None for c in calls),
        "calls": len(calls),
        "success": sum(not c["error"] for c in calls),
        "tokens": sum(c["total_tokens"] or 0 for c in calls),
        "cost": str(sum(known)) if known and len(known) == len(calls) else None,
    }


def latest_pilot():
    first = pilot(RUNS / "p7-live")
    recheck = pilot(RUNS / "p7-recheck")
    if not recheck or {r["id"] for r in recheck["new"]} != set(PINNED):
        return first
    recheck["previous_429"] = sum(r["status"] == 429 for r in first["new"]) if first else None
    return recheck


def render(folder, name, target, payload):
    template = Path(__file__).with_name(name + ".html").read_text("utf8")
    content = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (folder / target).write_text(template.replace("__DATA__", content), encoding="utf8")


def build(folder, files):
    data = compare(folder, BASE)
    # 同一套成图要求原文件摘要与冻结输入、四图尺寸、模型调用记录均核验通过。
    if len(data["rows"]) != 42 or data["summary"]["new"]["passed"] != 168:
        raise ValueError("验收套数或商品来源未通过")
    pinned = read(BASE / "manifest.json")["stamp"]
    stamp = read(folder / "manifest.json")["stamp"]
    for k in (
        "eval/suites/blind-42.json",
        "knowledge/product_feed.json",
        "knowledge/product_sources.jsonl",
        "configs/product_feeds.json",
    ):
        if pinned[k] != stamp[k]:
            raise ValueError("测试集或事实快照变更")
    batch, pairs = survey(data)
    samples = []
    cases = []
    for r in data["rows"]:
        s = r["new"]["selling"]
        sides = [r[k]["frames"]["feature"] for k in ("old", "new")]
        if r["old"]["frames"]["white"]["hash"] != r["new"]["frames"]["white"]["hash"]:
            raise ValueError("白底图异常变化 " + r["id"])
        cases.append(
            {
                "id": r["id"],
                "category": r["category"],
                "delta": r["delta"],
                "choice": s["choice"],
                "edit": s.get("edits", {}).get(s["choice"], ""),
                "tried": bool(s.get("edits")),
                "fact": s["primary"],
                "changed": revision(r),
                "values": [{k: a[k] for k in ("text", "ad", "hash")} for a in sides],
            }
        )
        if r["id"] not in pairs:
            continue
        options = []
        for side, root in zip(sides, (BASE, folder), strict=True):
            path = root / r["id"] / "feature.jpg"
            if digest(path) != side["hash"]:
                raise ValueError("图片已替换")
            options.append({"key": side["hash"], "text": side["text"]})
        # 统一照片与排版，避免把背景或字色的偏好误计为文案偏好。
        neutral = folder / r["id"] / "white.jpg"
        if digest(neutral) != r["new"]["frames"]["white"]["hash"]:
            raise ValueError("盲测底图已替换")
        RNG.shuffle(options)
        samples.append(
            {
                "id": r["id"],
                "category": r["category"],
                "options": options,
                "image": base64.b64encode(neutral.read_bytes()).decode("ascii"),
            }
        )
    if not samples:
        raise ValueError("没有可比较的改稿")
    human = tally(data, [read(f) for f in files])
    result = {
        "batch": batch,
        "equal": {
            k: sum(
                r["old"]["frames"][k]["hash"] == r["new"]["frames"][k]["hash"] for r in data["rows"]
            )
            for k in ("white", "scene", "detail")
        },
        "summary": data["summary"],
        "human": human,
        "cases": cases,
        "live": latest_pilot(),
    }
    save(folder / "purchase.json", result)
    render(folder, "purchase_report", "summary.html", result)
    if not files or not (folder / "blind.html").is_file():
        render(folder, "buyer_blind", "blind.html", {"batch": batch, "samples": samples})
    print(
        "changed",
        len(samples),
        "eligible edits",
        sum(r["tried"] for r in cases),
        "human",
        human["responses"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--votes", nargs="*", type=Path, default=[])
    mode.add_argument(
        "--refresh-live", action="store_true", help="只读取实测记录，保留既有盲测统计和问卷"
    )
    args = cli.parse_args()
    if args.refresh_live:
        result = read(FOLDER / "purchase.json")
        result["live"] = latest_pilot()
        save(FOLDER / "purchase.json", result)
        render(FOLDER, "purchase_report", "summary.html", result)
    else:
        build(FOLDER, args.votes)
