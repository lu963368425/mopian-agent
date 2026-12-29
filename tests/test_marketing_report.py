"""Report checks run without the private gallery, model weights or archived photos."""

import pytest

from eval import marketing_report as report
from eval.suite import digest, save


def test_count_headlines_and_campaigns_after_normalization():
    def row(*titles):
        copy = {k: {"headline": t} for k, t in zip(report.ROLES, titles, strict=True)}
        return {"new": {"copy": copy, "elapsed": 1, "ad": 3, "names": 0}}

    result = report.measure(
        [
            row("你好！", "见一面", "还等你"),
            row("你 好", "见一面", "还等你"),
            row("你好", "你好？", "明天见"),
        ],
        "new",
    )
    assert result["unique_headlines"] == 4
    assert result["unique_sets"] == 2
    assert result["inside"] == 1


def test_same_product_context_must_keep_retrieval_and_delivered_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "CONTEXTS", {"A": "指明受众"})
    regular, targeted = tmp_path / "regular", tmp_path / "targeted"
    for base in (regular, targeted):
        (base / "A").mkdir(parents=True)
    save(regular / "manifest.json", {"stamp": {}, "prompt": "套图"})
    save(targeted / "manifest.json", {"stamp": {"prompts": {"A": "套图指明受众"}}})
    image = targeted / "A/scene.jpg"
    image.write_bytes(b"fixture")
    copy = {"scene": {"headline": "周末，背上就走"}}
    save(targeted / "A/copy.json", copy)
    save(
        targeted / "A/marketing.json",
        {"ranked": [{"copy": copy}], "strategy": {}, "safety": {"scene": True}},
    )
    row = {
        "ok": True,
        "calls": 0,
        "case": {"id": "A"},
        "identified": "背包",
        "subject": [{"asset": "bag"}],
        "design": [{"asset": "one"}, {"asset": "two"}],
        "shots": {"scene": {"sha256": digest(image)}},
    }
    for base in (regular, targeted):
        save(base / "A/result.json", row)
    assert report.audience_cases(regular, targeted)["A"]["copy"] == copy
    save(targeted / "A/result.json", dict(row, design=row["design"][::-1]))
    with pytest.raises(ValueError, match="参考图排序"):
        report.audience_cases(regular, targeted)
    save(targeted / "A/result.json", row)
    save(targeted / "A/copy.json", {"scene": {}})
    with pytest.raises(ValueError, match="未落图"):
        report.audience_cases(regular, targeted)
    image.write_bytes(b"different")
    with pytest.raises(ValueError, match="校验失败"):
        report.audience_cases(regular, targeted)
