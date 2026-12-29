"""Only use small fixtures here. The full photo benchmark is a separate CLI target."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from eval.contracts import check_row, verify_hits
from eval.engine import api_cost, block_network
from eval.metrics import (
    VIEWS,
    compatible,
    costs,
    gates,
    measure,
    pair_delta,
    percentile95,
    summarize,
)
from eval.report import HERE, csv_export, render_html
from eval.runner import location
from eval.suite import digest, load_cases, read, save


def example(i=1):
    return {
        "case": {"id": f"P{i:03d}", "key": f"test:{i}", "category": "香水"},
        "ok": True,
        "arm": "hybrid",
        "elapsed": 9,
        "calls": 0,
        "cost": "0",
        "steps": {"create_product_set": 5},
        "shots": {name: {"ad": None if name == "white" else 3, "cosine": 0.86} for name in VIEWS},
        "subject": [{"key": "other:1", "category": "香水"}, {"key": "other:2", "category": "水瓶"}],
        "design": [],
    }


def test_frozen_suite():
    rows = load_cases()
    assert len(rows) == len({r["key"] for r in rows}) == len({r["sha256"] for r in rows}) == 100
    counts = Counter(r["category"] for r in rows)
    assert len(counts) == 21 and set(counts.values()) == {4, 5}


def test_contamination():
    r = example()
    r["subject"][0]["key"] = r["case"]["key"]
    with pytest.raises(ValueError, match="自身"):
        measure(r)
    r["subject"][0]["key"] = "other:2"
    with pytest.raises(ValueError, match="重复"):
        measure(r)


def test_independent_holdout_recheck():
    r = example()
    r.update(filters={"subject": {"ranks": [2], "top_k": 5}, "design": {"ranks": [], "top_k": 5}})
    r["subject"] = [
        {"asset": "a", "category": "香水", "key": "other", "score": 0.75, "clip_cosine": 0.8}
    ]
    hold = SimpleNamespace(
        begin=lambda key: None,
        seen=set(),
        digests=set(),
        origins={"a": {"other"}},
        names={"other": "别名"},
        excluded={"other"},
        duplicate=lambda *args: False,
    )
    with pytest.raises(ValueError, match="同源"):
        verify_hits(r, hold, {"a": ("subject", "other", "香水")})
    hold.excluded.clear()
    hold.duplicate = lambda *args: True
    with pytest.raises(ValueError, match="重复候选"):
        verify_hits(r, hold, {"a": ("subject", "other", "香水")})


def test_fixed_denominator_and_paired_failures():
    r = example()
    assert measure(r)["subject"] == 0.2
    assert measure(r)["design"] == 0
    assert measure(r)["aesthetic"] == 3
    assert measure(r)["render"] == 5
    assert measure(r)["elapsed"] == 9
    second = example(2)
    failed = dict(second, ok=False, subject=[], error="decode")
    stats = summarize([r, failed])
    assert (stats["success"], stats["subject"], stats["consistency"]) == (1, 0.1, 0.86)
    paired = pair_delta([r, second], [r, failed])
    assert paired["subject"]["delta"] == -0.1
    assert paired["subject"]["n"] == 2 and paired["consistency"]["n"] == 1
    with pytest.raises(ValueError):
        pair_delta([r, second], [failed, r])


def test_cost_and_coverage():
    assert api_cost(SimpleNamespace(requests=0)) == "0"
    assert api_cost(SimpleNamespace(requests=3, unpriced=1, cost_cny="0.02")) is None
    assert costs([dict(example(), calls=1, cost=None)])["api_cny"] is None
    assert costs([dict(example(), calls=1, cost=v) for v in ("0.1", "0.2")])["api_cny"] == 0.3
    assert percentile95(range(1, 101)) == 95
    assert percentile95([]) is None
    with pytest.raises(PermissionError):
        block_network("socket.connect", ())


@pytest.mark.parametrize("wrong", [float("nan"), None, 6, True])
def test_invalid_shot_rejected(wrong):
    r = example()
    r["shots"]["scene"]["ad"] = wrong
    with pytest.raises(ValueError):
        measure(r)


def test_incompatible_inputs():
    s = {
        "suite": "foo",
        "gallery": "bar",
        "models": "cat",
        "schema": 1,
        "count": 100,
        "adapter": "v1",
    }
    compatible(dict(s, git="old"), dict(s, git="new"))
    for k in s:
        with pytest.raises(ValueError, match=k):
            compatible(s, {**s, k: None})


def test_closed_on_quality_or_completion_or_fee_regression():
    rules = read(HERE / "gates.json")
    a = [example(i) for i in range(100)]
    b = [example(i) for i in range(100)]
    info = {"dirty": False, "workers": 4, "host": []}

    def check():
        return gates(summarize(a), summarize(b), pair_delta(a, b), rules, [info, info])

    assert check() == []
    for row in b:
        row["subject"] = []
        row["steps"]["create_product_set"] = 9
    b[0].update(ok=False, cost=None, unpriced=1, calls=1)
    assert len(check()) == 4


def test_check_row_and_seal(tmp_path):
    r = example()
    r.update(ok=False, error="inspect_product")
    f = tmp_path / "hybrid/P001/result.json"
    f.parent.mkdir(parents=True)
    save(f, r)
    hashes = {"hybrid/P001/result.json": digest(f)}
    assert check_row(tmp_path, r["case"], "hybrid", hashes) == r
    save(f, dict(r, ok=True))
    with pytest.raises(ValueError, match="封存"):
        check_row(tmp_path, r["case"], "hybrid", hashes)


def test_html_and_csv_export(tmp_path):
    hostile = {"sample": "</script><script>alert(1)</script>"}
    page = render_html(hostile)
    assert hostile["sample"] not in page and "/*REPORT_JS*/" not in page
    assert json.loads(page.split('id="data">')[1].split("</script>")[0]) == hostile
    output = tmp_path / "cases.csv"
    csv_export(output, [[example()], [example()]], ["a", "b"])
    assert len(output.read_text(encoding="utf-8-sig").splitlines()) == 3
    for name in ("../foo", "gallery", "..", "=cmd", "a/b"):
        with pytest.raises(ValueError):
            location(name)


def test_git_baseline_and_frozen_inputs_are_aligned():
    from eval.suite import SUITE

    baseline = read(HERE / "baselines/p19.json")
    assert baseline["profiles"] == ["p19/visual", "p19/hybrid"]
    for manifest, overview in zip(baseline["manifests"], baseline["overview"], strict=True):
        assert manifest["stamp"]["suite"] == digest(SUITE)
        assert overview["n"] == len(load_cases())
    assert len(set(baseline["evidence_sha256"])) == 1
