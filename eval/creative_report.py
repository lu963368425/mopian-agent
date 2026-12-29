"""Compare the same frozen images. No service, judge API or production database required."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

from PIL import Image

from app.application.evaluation.campaign import structure
from eval.blind import load_blind
from eval.suite import RUNS, digest, read, save

ROLES = ("scene", "feature", "detail")
BASE = RUNS / "p12-verified"


def item(case, folder):
    directory = folder / case["id"]
    result = read(directory / "result.json")
    audit = read(directory / "marketing.json")
    if result["case"] != case or not result["ok"] or result["calls"] or float(result["cost"]):
        raise ValueError(f"输入或计费口径不匹配 {directory}")
    copy = read(directory / "copy.json")
    frames = {}
    grids = []
    for role in (*ROLES, "white"):
        shot = result["shots"][role]
        path = directory / (role + ".jpg")
        if digest(path) != shot["sha256"]:
            raise ValueError(f"文件摘要不一致 {path}")
        with Image.open(path) as src:
            if src.size != (1600, 1600):
                raise ValueError(f"分辨率不一致 {path}")
            if role in ROLES:
                grids.append(structure(src))
        choices = audit.get("art", {}).get(role, [])
        row = choices[0] if choices else {}
        metrics = row.get("metrics", {})
        frames[role] = {
            "ad": shot["ad"],
            "identity": shot["cosine"],
            "source": audit["safety"][role],
            "text": copy[role],
            "title": row.get("title", ""),
            "hash": shot["sha256"],
            "sizes": [metrics.get("title_px"), metrics.get("caption_px")],
        }
    return {
        "frames": frames,
        "score": mean(frames[k]["ad"] for k in ROLES),
        "identity": mean(frames[k]["identity"] for k in ROLES),
        "similarity": mean(float(a @ b) for a, b in combinations(grids, 2)),
        "editorial": audit["strategy"].get("editorial"),
        "selling": audit["strategy"].get("selling"),
        "research": audit["strategy"].get("research"),
        "steps": audit.get("steps", []),
    }


def summarize(values):
    frames = [each["frames"][k] for each in values for k in ROLES]
    return {
        "ad": round(mean(row["score"] for row in values), 4),
        "identity": round(mean(row["identity"] for row in values), 4),
        "similarity": round(mean(row["similarity"] for row in values), 4),
        "passed": sum(frame["source"] for row in values for frame in row["frames"].values()),
        "text": sum(bool(f["text"]) for f in frames),
        "unique": len({f["text"]["headline"] for f in frames if f["text"]}),
        "roles": {k: round(mean(row["frames"][k]["ad"] for row in values), 4) for k in ROLES},
    }


def compare(folder, base=BASE):
    first, second = read(base / "manifest.json"), read(folder / "manifest.json")
    if first["prompt"] != second["prompt"] or any(
        second["stamp"].get(k) != v
        for k, v in first["stamp"].items()
        if k.endswith((".npz", ".sqlite3", "ocr-v1.json"))
    ):
        raise ValueError("提示词或底库版本不同")
    pairs = []
    for case in load_blind():
        old, new = (item(case, root) for root in (base, folder))
        original = RUNS / "p21-gallery" / "queries" / case["id"]
        pairs.append(
            {
                "source_available": original.is_file() and digest(original) == case["sha256"],
                "id": case["id"],
                "category": case["category"],
                "old": old,
                "new": new,
                "delta": round(new["score"] - old["score"], 5),
            }
        )
    summary = {key: summarize([p[key] for p in pairs]) for key in ("old", "new")}
    summary.update(
        size=len(pairs),
        improved=sum(p["delta"] > 0 for p in pairs),
        declined=sum(p["delta"] < 0 for p in pairs),
        changed=sum(
            1
            for p in pairs
            for k in ROLES
            if p["new"]["frames"][k]["text"]
            and p["old"]["frames"][k]["text"] != p["new"]["frames"][k]["text"]
        ),
        revised_features=sum(
            1
            for p in pairs
            if p["new"]["frames"]["feature"]["text"]
            and p["old"]["frames"]["feature"]["text"] != p["new"]["frames"]["feature"]["text"]
        ),
        omitted_features=[p["id"] for p in pairs if not p["new"]["frames"]["feature"]["text"]],
        feature_evidence=sum(
            bool((p["new"]["editorial"] or {}).get("anchors", {}).get("feature"))
            for p in pairs
            if p["new"]["frames"]["feature"]["text"]
        ),
        white_equal=sum(
            p["old"]["frames"]["white"]["hash"] == p["new"]["frames"]["white"]["hash"]
            for p in pairs
        ),
        pending=[p["id"] for p in pairs if not p["new"]["editorial"]["combinations"]],
    )
    if base.name in ("p3-product", "p4-brand", "p5-evidence", "p6-consumer"):
        summary["brand"] = audit_selling(pairs)
    if base.name in ("p4-brand", "p5-evidence", "p6-consumer"):
        summary["buyer"] = audit_research(pairs)
    if base.name in ("p5-evidence", "p6-consumer"):
        from app.application.retrieval import feed

        if any(
            digest(p) != second["stamp"].get(str(p.relative_to(feed.ROOT)))
            for p in (feed.SEED, feed.MANIFEST)
        ):
            raise ValueError("订阅配置或种子已改变")
        seeds = feed.load(feed.SEED, feed.manifest())
        unique = {r.digest: r for row in seeds.values() for r in row.reviews}
        hits = [
            p
            for p in pairs
            if any(
                h.get("automatic") and h["kind"] == "评价"
                for h in (p["new"]["research"] or {}).get("sources", [])
            )
        ]
        summary["feed"] = {
            "products": len(seeds),
            "reviews": len(unique),
            "tagged": sum(bool(v.topics) for v in unique.values()),
            "auto_hits": len(hits),
            "new_choice": summary["brand"]["choices"].get("购买理由", 0),
            "specs": sum(bool(s.spec) for s in seeds.values()),
            "details": sum(bool(s.detail) for s in seeds.values()),
        }
    return {
        "summary": summary,
        "rows": pairs,
        "prompt": first["prompt"],
        "base": base.name,
        "run": folder.name,
    }


def audit_selling(pairs):
    reports = []
    for p in pairs:
        new = p["new"]
        steps = new["steps"]
        report = new["selling"]
        if (
            not report
            or steps.count("selling_copy") != 1
            or not steps.index("edit_campaign")
            < steps.index("selling_copy")
            < steps.index("direct_shots")
        ):
            raise ValueError("卖点工具未按顺序执行 " + p["id"])
        if report["choice"] and not any(
            v["voice"] == report["choice"] and v["text"] == new["frames"]["feature"]["text"]
            for v in report["voices"]
        ):
            raise ValueError("选稿与成图文案不一致 " + p["id"])
        reports.append(report)
    references = [r for s in reports for r in s["references"]]
    return {
        "runs": len(reports),
        "trials": sum(bool(s.get("trial")) for s in reports),
        "switched": sum(s.get("trial") == s["choice"] for s in reports if s.get("trial")),
        "choices": dict(Counter(s["choice"] or "未选稿" for s in reports)),
        "three": sum(
            {"产品说明", "设计叙事", "日常对话"}.issubset(v["voice"] for v in s["voices"])
            for s in reports
        ),
        "hits": sum(bool(s["references"]) for s in reports),
        "references": len(references),
        "unique_cases": len({r["id"] for r in references}),
        "candidates": sum(len(s["voices"]) for s in reports),
        "filtered": sum(sum(s["rejected"].values()) for s in reports),
    }


def audit_research(pairs):
    """固定同图回放不得从本品编号或绑定图片召回详情。按有消费动机的样本对照同一套词表。"""
    from unittest.mock import patch

    from app.application.evaluation.selling_review import supports
    from app.application.retrieval import feed
    from app.application.retrieval.product_knowledge import knowledge, topics

    with patch.object(feed, "LIVE", feed.SEED):
        indices = knowledge().index
    receipts = {
        (e.identity[:16], e.kind, e.page, e.topic) for group in indices.values() for e in group
    }
    total = Counter(
        {
            "hits": 0,
            "applied": 0,
            "reviews": 0,
            "old": 0,
            "new": 0,
            "specs": 0,
            "details": 0,
            "adopted": 0,
            "changed": 0,
        }
    )
    distinct = set()
    for p in pairs:
        s = p["new"]["selling"]
        b = p["new"]["research"]
        if not b:
            continue
        if b["binding"] or b["facts"] or any(h["scope"] == "本品" for h in b["sources"]):
            raise ValueError("出现测试商品绑定 " + p["id"])
        for h in b["sources"]:
            if (h["source_id"], h["kind"], h["page"], h["topic"]) not in receipts:
                raise ValueError("来源记录不存在 " + p["id"])
        reviews = [h for h in b["sources"] if h["kind"] == "评价"]
        total["hits"] += int(bool(reviews))
        total["reviews"] += len(reviews)
        distinct.update(h["source_id"] for h in reviews)
        total["specs"] += int(any(h["kind"] == "规格" for h in b["sources"]))
        total["details"] += int(any(h["kind"] == "详情" for h in b["sources"]))
        eligible = any("回应顾虑" in v["scores"] for v in s["voices"])
        if not eligible:
            if s["choice"] == "消费场景":
                raise ValueError("无评价依据 " + p["id"])
            continue
        if not (
            b["basis"] == s["primary"]
            and b["basis"] in s["facts"]
            and any(h["topic"] == b["angle"] for h in reviews)
        ):
            raise ValueError("缺少本品与评价双重证据 " + p["id"])
        total["applied"] += 1
        total["adopted"] += int(s["choice"] == "消费场景")
        total["changed"] += int(
            p["old"]["frames"]["feature"]["text"] != p["new"]["frames"]["feature"]["text"]
        )
        for side in ("old", "new"):
            c = p[side]["frames"]["feature"]["text"]
            line = c["headline"] + c["subtitle"] if c else ""
            if side == "new" and not supports(line, b["basis"]):
                raise ValueError("成稿丢失本品依据 " + p["id"])
            total[side] += int(any(word in line for word in topics()[b["angle"]].terms))
    return {**total, "unique_reviews": len(distinct)}


def tally(data, ballots):
    """Only count choices for the exact images shown. Never mix votes with model ratings."""
    index = {row["id"]: row for row in data["rows"]}
    results = {role: Counter() for role in (*ROLES, "white")}
    for ballot in ballots:
        if any(ballot[k] != data[k] for k in ("base", "run")):
            raise ValueError("盲选批次不匹配")
        seen = set()
        for item in ballot["votes"]:
            name, role, side = item["id"], item["role"], item["side"]
            if (name, role) in seen or name not in index or role not in results:
                raise ValueError("样本重复或不存在")
            seen.add((name, role))
            entry = index[name]
            if any(
                item[label] != entry[ver]["frames"][role]["hash"]
                for label, ver in (("before", "old"), ("after", "new"))
            ):
                raise ValueError("图片摘要不匹配")
            if side not in ("0", "1", "tie", "neither") or type(item["swapped"]) is not bool:
                raise ValueError("未知选项")
            choice = (
                side
                if side in ("tie", "neither")
                else "new"
                if (side == "0") == item["swapped"]
                else "old"
            )
            if choice != item["choice"]:
                raise ValueError("左右顺序与选择不匹配")
            results[role][choice] += 1
    return results


def build(folder, base=BASE):
    data = compare(folder, base)
    template = Path(__file__).with_name("creative_report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    report = template.replace("__DATA__", payload)
    save(folder / "comparison.json", data)
    (folder / "report.html").write_text(report, encoding="utf-8")
    print(json.dumps(data["summary"], ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument(
        "--base",
        choices=[BASE.name, "p3-release", "p3-product", "p4-brand", "p5-evidence", "p6-consumer"],
        default=BASE.name,
    )
    cli.add_argument("--votes", nargs="+", type=Path, help="只读汇总不同评审人导出的 JSON")
    args = cli.parse_args()
    if not args.name.replace("-", "").isalnum():
        cli.error("请指定独立运行目录名称")
    if args.votes:
        if len({f.resolve() for f in args.votes}) != len(args.votes):
            cli.error("请勿重复提交同一文件")
        print(
            json.dumps(
                tally(compare(RUNS / args.name, RUNS / args.base), map(read, args.votes)),
                ensure_ascii=False,
            )
        )
    else:
        build(RUNS / args.name, RUNS / args.base)
