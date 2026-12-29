"""Comparable per-product units. Missing retrieval slots count against the fixed K."""

import math
from decimal import Decimal
from statistics import fmean, median

import numpy as np

SPACES = ("subject", "design")
VIEWS = ("scene", "white", "feature", "detail")
PAIRED = (*SPACES, "consistency", "aesthetic", "render", "elapsed")


def compatible(a, b):
    # Code/commit and strategy may change. Mixing inputs or measuring rules is invalid.
    for field in ("schema", "suite", "gallery", "models", "adapter", "count"):
        if a[field] != b[field]:
            raise ValueError(f"两次评估 {field} 不一致，无法配对")


def finite(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("指标缺失或超出范围")
    return value


def precision(row, space):
    hits = row[space]
    if len(hits) > 5 or len({h["key"] for h in hits}) != len(hits):
        raise ValueError("同库商品重复或候选过多")
    if any(h["key"] == row["case"]["key"] for h in hits):
        raise ValueError("召回了样本自身")
    return sum(h["category"] == row["case"]["category"] for h in hits) / 5


def measure(row):
    result = {s: precision(row, s) for s in SPACES}
    result.update({"consistency": None, "aesthetic": None, "render": None, "elapsed": None})
    if row["ok"]:
        shots = row["shots"]
        if set(shots) != set(VIEWS):
            raise ValueError("套图不完整")
        result.update(
            consistency=fmean(finite(shots[k]["cosine"], -1, 1) for k in VIEWS),
            aesthetic=fmean(finite(shots[k]["ad"], 1, 5) for k in VIEWS if k != "white"),
            render=finite(row["steps"]["create_product_set"], 0, 86400),
            elapsed=finite(row["elapsed"], 0, 86400),
        )
    return result


def percentile95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


def costs(rows):
    unknown = sum(r.get("unpriced", 0) > 0 or r["cost"] is None for r in rows)
    known = sum((Decimal(r["cost"]) for r in rows if r["cost"] is not None), Decimal(0))
    if not known.is_finite() or known < 0:
        raise ValueError("费用无效")
    return {
        "api_cny": None if unknown else float(known),
        "unknown_cost": unknown,
        "requests": sum(r["calls"] for r in rows),
        "tokens": sum(r.get("tokens", 0) for r in rows),
    }


def summarize(rows):
    measures = [measure(row) for row in rows]
    out = {
        "n": len(rows),
        "success": sum(r["ok"] for r in rows),
        "manual": sum(r.get("review") == "manual" for r in rows),
        "identified": fmean(r.get("identified") == r["case"]["category"] for r in rows),
        **costs(rows),
    }
    for s in SPACES:
        out[s + "_p1"] = fmean(
            bool(r[s]) and r[s][0]["category"] == r["case"]["category"] for r in rows
        )
        out[s + "_coverage"] = sum(len(r[s]) for r in rows) / (5 * len(rows))
    for name in PAIRED:
        values = [m[name] for m in measures if m[name] is not None]
        out[name] = fmean(values) if values else None
        if name in ("render", "elapsed"):
            out[name + "_p50"] = median(values) if values else None
            out[name + "_p95"] = percentile95(values)
    out["views"] = {}
    for view in VIEWS:
        samples = [r["shots"][view] for r in rows if r["ok"]]
        out["views"][view] = {
            "consistency": fmean(s["cosine"] for s in samples) if samples else None,
            "aesthetic": fmean(s["ad"] for s in samples) if samples and view != "white" else None,
        }
    return out


def pair_delta(before, after):
    if not before or [r["case"] for r in before] != [r["case"] for r in after]:
        raise ValueError("用例顺序或来源不一致")
    pairs = [(measure(a), measure(b)) for a, b in zip(before, after, strict=True)]
    out = {}
    for k in PAIRED:
        differences = np.array(
            [b[k] - a[k] for a, b in pairs if a[k] is not None and b[k] is not None]
        )
        interval = None
        if len(differences) > 1:
            rng = np.random.default_rng(1901)
            means = rng.choice(differences, (2000, len(differences))).mean(axis=1)
            interval = np.quantile(means, [0.025, 0.975]).tolist()
        out[k] = {
            "n": len(differences),
            "delta": float(differences.mean()) if len(differences) else None,
            "ci95": interval,
            "up": int((differences > 1e-9).sum()),
            "down": int((differences < -1e-9).sum()),
        }
    return out


def gates(a, b, paired, policy, stamps):
    reasons = []
    if a["n"] != policy["count"] or b["n"] != policy["count"]:
        reasons.append("样本数不足，不能作为正式基准")
    if any(s["dirty"] for s in stamps):
        reasons.append("运行时源码含未提交改动")
    if any(stamps[0][k] != stamps[1][k] for k in ("workers", "host")):
        reasons.append("硬件环境或并发配置变化，耗时待复核")
    if b["success"] < b["n"] * policy["min_success"] or b["success"] < a["success"]:
        reasons.append("候选套图未全部完成或完成率下降")
    labels = dict(
        zip(
            (*SPACES, "consistency", "aesthetic"),
            ("主体检索", "设计检索", "商品一致性", "商业审美"),
            strict=True,
        )
    )
    for k, tolerance in policy["max_drop"].items():
        change = paired[k]["delta"]
        if change is None or change < -tolerance - 1e-9:
            reasons.append(labels[k] + "缺失或降幅超过阈值")
    if (
        not a["render_p95"]
        or not b["render_p95"]
        or b["render_p95"] > a["render_p95"] * policy["max_render_p95_ratio"]
    ):
        reasons.append("生成 P95 缺失或耗时增幅过高")
    if any(
        s["api_cny"] is None or s["api_cny"] > policy["max_api_cny"] or s["requests"]
        for s in (a, b)
    ):
        reasons.append("费用缺失、超限或发生外部调用")
    return reasons
