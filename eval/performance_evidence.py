"""Cross-check local retrieval against the published job plans and OTel trace identities."""

import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing


def audit(data, expected):
    traces = defaultdict(Counter)
    names = (
        "local.vision",
        "local.clip.images",
        "local.siglip2_dinov2.images",
        "local.ppocrv5.package",
        "tool.search_subjects",
        "tool.search_designs",
        "tool.analyze_references",
        "design.direct_shots",
    )
    log = data / "traces/spans.jsonl"
    for line in log.read_text().splitlines():
        span = json.loads(line)
        if span["name"] in names and span["status"] != "ERROR":
            traces[span["trace_id"]][span["name"]] += 1
    with closing(sqlite3.connect(f"file:{data}/studio.sqlite3?mode=ro", uri=True)) as db:
        plans = [
            json.loads(plan)
            for (plan,) in db.execute(
                """SELECT j.plan FROM jobs j JOIN queue_tasks q ON j.id=q.id
            WHERE j.state='done' AND q.state='done' AND j.id!='demo'"""
            )
        ]
    if len(plans) != expected:
        raise ValueError("已结算作品数不符")
    ids = {p["execution"]["trace_id"] for p in plans}
    if not all(ids) or len(ids) != expected or not ids <= traces.keys():
        raise ValueError("作品与本地追踪对应关系异常")
    refs = Counter(str(len(p["references"]["samples"])) for p in plans)
    return {
        "deliveries": len(plans),
        "distinct_traces": len(ids),
        "sample_histogram": dict(refs),
        "observed": {name: sum(traces[t][name] > 0 for t in ids) for name in names},
        "model_calls": sum(p["execution"]["requests"] for p in plans),
    }
