"""Offline checks for the published P0 measurements, with no application setup."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import pytest

from eval.performance_report import DEFAULT, cost_receipt, percentile, render, stats, summarize


@pytest.fixture
def record():
    return json.loads(DEFAULT.read_text())


def test_percentile_and_weighted_batch_rate():
    assert percentile([1, 40, 5, 20], 0.95) == 40
    assert percentile([1, 40, 5, 20], 0.5) == 5
    assert percentile(list(range(1, 21)), 0.95) == 19
    s = {"submit_ms": 2, "age_ms": 6, "execute_ms": 3, "total_ms": 11}
    rows = [{"samples": [s, s], "profile": "chat", "seconds": n} for n in (10, 30)]
    summary = stats(rows)
    assert summary["per_min"] == 6
    assert summary["count"] == 4


def test_release_has_two_orders_and_verified_exports(record):
    summary = summarize(record)
    assert sum(x["count"] for x in summary["set"].values()) == 48
    assert sum(x["count"] for x in summary["chat"].values()) == 96
    for p in ("set", "chat"):
        assert [b["workers"] for b in record["batches"] if b["profile"] == p] == [1, 2, 4, 4, 2, 1]
    assert all(b["pending"] == 0 for b in record["batches"])
    # The frozen release combines the original measurements with a separate read-only audit.
    raw = {
        k: v for k, v in record.items() if k not in {"verification", "audit_source", "raw_sha256"}
    }
    payload = (json.dumps(raw, ensure_ascii=False, indent=2) + "\n").encode()
    assert hashlib.sha256(payload).hexdigest() == record["raw_sha256"]
    assert record["verification"]["sample_histogram"] == {"6": 49}


def test_interrupted_or_unbalanced_results_are_not_publishable(record):
    record.pop("finished")
    with pytest.raises(ValueError, match="未完成"):
        summarize(record)
    record["finished"] = "finished"
    record["batches"].pop()
    with pytest.raises(ValueError, match="轮次"):
        summarize(record)


def test_unacknowledged_or_repeated_work_is_not_silently_dropped(record):
    record["takeover"]["counts"]["tool.search_subjects"] += 1
    with pytest.raises(ValueError, match="恢复"):
        summarize(record)
    record["batches"][0]["pending"] = 1
    with pytest.raises(ValueError, match="排空"):
        summarize(record)


def test_partial_trace_coverage_is_detected(record):
    record["verification"]["distinct_traces"] -= 1
    with pytest.raises(ValueError, match="追踪"):
        summarize(record)


def test_chart_rejects_timing_and_payment_mismatches(record):
    first = record["batches"][0]
    first["seconds"] += 1
    with pytest.raises(ValueError, match="耗时"):
        summarize(record)
    first["seconds"] -= 1
    first["samples"][0]["requests"] = 1
    with pytest.raises(ValueError, match="计费"):
        summarize(record)


def test_external_sample_is_priced_separately():
    row = json.loads(DEFAULT.with_name("p20-live.json").read_text())
    receipt = cost_receipt(row)
    assert receipt["tokens"] == 5996
    assert Decimal(receipt["cost"]) == Decimal("0.101644")
    row["calls"][2]["cost_cny"] = "0"
    with pytest.raises(ValueError, match="回执"):
        cost_receipt(row)
    row["calls"][2]["cost_cny"] = None
    with pytest.raises(ValueError, match="未知"):
        cost_receipt(row)


def test_portable_html_uses_frozen_evidence(record, tmp_path):
    page = render(DEFAULT)
    assert page == (Path(__file__).resolve().parents[1] / "docs/p0-report.html").read_text()
    assert "data:image/svg+xml;base64," in page
    assert "<script src=" not in page and "file:///" not in page
    assert "__P0_MEASUREMENTS__" not in page
    record["prompt"] = "</script><script>oops()"
    path = tmp_path / "run.json"
    path.write_text(json.dumps(record))
    assert record["prompt"] not in render(path)
