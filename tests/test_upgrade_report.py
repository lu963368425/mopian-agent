"""The reported deltas must be reproducible without customer data or model weights."""

import pytest

from eval.upgrade_report import BASELINE, PAGE, prepare, read, render


def test_paired_evidence_and_published_page():
    raw = read(BASELINE)
    report = prepare(raw)
    assert render(raw) == PAGE.read_text()
    assert report["decisions"]["plan"] == 48
    assert len(report["ads"]["rows"]) == 42
    assert {row["id"] for row in report["ads"]["rows"]} == {
        row["id"] for row in report["regression"]["records"] if row["id"].startswith("B")
    }
    for row in report["ads"]["rows"]:
        attempts = row["attempts"]
        assert len(attempts) == len({(a["role"], a["index"]) for a in attempts}) <= 2
        assert all(a["result"] == "retained" for a in attempts[:-1])
    c = report["inference"]["counters"]
    assert c["image_items"] == c["image_hits"] + c["encoded_images"] + c.get("coalesced", 0)
    assert report["regression"]["probe"]["stats"]["counters"]["cross_request_forwards"] >= 1


@pytest.mark.parametrize("case", ["source", "load", "fallback", "accuracy", "query", "policy"])
def test_refuse_invalid_evidence(case):
    raw = read(BASELINE)
    if case == "source":
        raw["performance"]["photo"] = "other"
    elif case == "load":
        raw["performance"]["inference"]["counters"]["loads_pair"] += 1
    elif case == "fallback":
        next(b for b in raw["performance"]["batches"] if b["profile"] == "set")["samples"][0][
            "inference_fallbacks"
        ] = 1
    elif case == "accuracy":
        raw["regression"]["summary"]["P"][0]["subject"] -= 1
    elif case == "query":
        raw["regression"]["records"][0]["id"] = "P002"
    else:
        raw["policy"][0]["after"] = "跳过"
    with pytest.raises(ValueError):
        prepare(raw)
