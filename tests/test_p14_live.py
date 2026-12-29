"""真实回执基线的离线复核，测试不得使用密钥或产生计费。"""

import csv
import json
from datetime import datetime
from decimal import Decimal

import pytest

from eval.p14_live import TZ, Ledger, cases, dimensions, usage_row, visibility
from eval.p14_live_report import SNAPSHOT, export, validate


def test_actual_receipts_and_totals(tmp_path):
    snapshot = json.loads(SNAPSHOT.read_text())
    report = export(snapshot, tmp_path)
    assert report == json.loads((tmp_path / "summary.json").read_text())
    assert "__DATA__" not in (tmp_path / "index.html").read_text()
    with (tmp_path / "pairs.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 136
    assert sum(int(row["总 Token"]) for row in rows) == 210508
    assert sum(Decimal(row["分摊费用（元）"]) for row in rows) == Decimal("0.08635284")
    assert [
        (s["kept"], s["total"], s["completed"], s["tested"]) for s in report["long"].values()
    ] == [(27, 63, 6, 24), (63, 63, 22, 24)]
    for arm in report["series"].values():
        assert arm["tested"] == arm["completed"] == 6
        assert arm["discussion"] == arm["discussion_show"] == 30
        assert arm["retention"] is None
    assert all(r["requests"] == 68 and r["tested"] == 38 for r in report["all"].values())


@pytest.mark.parametrize("fault", ["receipt", "total_tokens", "cost", "arm", "digest", "present"])
def test_inconsistent_receipt_rejected(fault):
    data = json.loads(SNAPSHOT.read_text())
    r = data["rows"][0]
    r[fault] = {
        "receipt": data["rows"][1]["receipt"],
        "total_tokens": 99,
        "cost": "0.0001",
        "arm": "p14",
        "digest": "bad",
        "present": [],
    }[fault]
    with pytest.raises(ValueError):
        validate(data)


def test_same_questions_and_comparable_tasks():
    suite = list(cases())
    assert [q["depth"] for q in suite[32:] if q["expected"]] == [5, 12, 18, 23, 30, 36]
    assert [q["expected"] for q in suite[32:] if q["expected"]] == ["white"] * 3 + ["detail"] * 3
    assert dimensions("原图为 1254 × 1254 像素。", "1254×1254")
    assert not dimensions("1254x1254 或 1600x1600", "1254×1254")
    case = suite[1]
    data = visibility(case, [{}, {"content": case["obsolete"] + "。".join(case["atoms"])}, {}])
    assert data["kept"] == data["total"] - 1 and data["stale"]


def test_do_not_substitute_estimates_for_missing_usage():
    now = datetime(2026, 12, 27, 19, 12, tzinfo=TZ)
    record = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_cache_hit_tokens": 60,
        "prompt_cache_miss_tokens": 40,
    }
    assert usage_row({"usage": record}, now)["cached_tokens"] == 60
    for key in ("total_tokens", "prompt_cache_hit_tokens"):
        with pytest.raises(ValueError):
            usage_row({"usage": {k: v for k, v in record.items() if k != key}}, now)
    with pytest.raises(ValueError):
        usage_row({"usage": record | {"prompt_cache_miss_tokens": 41}}, now)


def test_no_extra_spend(tmp_path):
    ledger = Ledger(tmp_path, False)
    now = datetime(2026, 12, 27, 19, 12, tzinfo=TZ)
    ledger.spent = Decimal(1)
    with pytest.raises(RuntimeError):
        ledger.reserve({"max_tokens": 2048}, {}, now)
    assert ledger.calls == 0
    ledger.spent = Decimal(0)
    ledger.calls = 136
    with pytest.raises(RuntimeError):
        ledger.reserve({"max_tokens": 2048}, {}, now)
    assert ledger.calls == 136
