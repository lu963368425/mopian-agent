"""No provider connections or runtime database required."""

from dataclasses import replace

import pytest

from app.domain.design.models import StudioError
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from eval.live import LIMITS, MODELS, CalibrationProvider
from eval.report import HERE, calibration, pixel_review
from eval.suite import SUITE, digest, load_cases, read, save


def settings():
    cfg = Settings()
    for role, (model, url) in MODELS.items():
        cfg = replace(cfg, **{role + "_model": model, role + "_url": url, role + "_key": "fixture"})
    return cfg


def test_inputs_and_receipt():
    live = read(HERE / "baselines/p20-live.json")
    assert live["suite"] == digest(SUITE)
    assert live["case"] == load_cases()[55]
    assert live["ok"] and live["usage"] == "photo"
    assert sum(live["counts"].values()) == len(live["calls"])
    assert sum(call["total_tokens"] or 0 for call in live["calls"]) == live["tokens"]
    assert all(live["counts"][role] <= cap for role, cap in LIMITS.items())


def test_calibration_limits_even_on_failure(tmp_path, monkeypatch):
    attempted = []

    def reject(*args):
        attempted.append(args)
        raise TimeoutError

    monkeypatch.setattr(ModelProvider, "request", reject)
    cfg = settings()
    with pytest.raises(StudioError):
        CalibrationProvider(replace(cfg, chat_url="https://example.org"), tmp_path)
    live = CalibrationProvider(cfg, tmp_path)
    model, endpoint = MODELS["image"]
    for denied in (
        {"model": model, "n": 2},
        {"model": model, "image": "data"},
        {"model": "different"},
    ):
        with pytest.raises(StudioError):
            live.request(endpoint, "fixture", denied, "test")
    with pytest.raises(StudioError):
        CalibrationProvider(cfg, None).request(endpoint, "fixture", {"model": model}, "test")
    assert not attempted
    for role, (model, url) in MODELS.items():
        for _ in range(LIMITS[role]):
            with pytest.raises(TimeoutError):
                live.request(url, "fixture", {"model": model}, "test")
        with pytest.raises(StudioError):
            live.request(url, "fixture", {"model": model}, "test")
    assert len(attempted) == sum(LIMITS.values())
    assert read(tmp_path / "attempts.json") == LIMITS


def test_calibration_checks_shot_integrity(tmp_path):
    rows = [{"case": {"id": "test"}}]
    assert calibration(tmp_path, rows, []) is None
    save(
        tmp_path / "live.json", {"case": rows[0]["case"], "ok": False, "plate_sha256": "incorrect"}
    )
    (tmp_path / "plate.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="图像与记录"):
        calibration(tmp_path, rows, [])


def test_missing_images_not_counted_as_pass(tmp_path):
    (stats,) = pixel_review([(tmp_path, "hybrid", {})], [[{"ok": False}]])
    assert not stats["n"]
    assert stats["border_clean"] is None


def test_layout_across_palette_changes(tmp_path):
    from PIL import Image, ImageDraw

    from eval.layout import SIMILAR, diagnose

    query = tmp_path / "query.png"
    Image.new("RGB", (320, 200)).save(query)
    for name, fill in (("detail", "yellow"), ("feature", "white")):
        img = Image.new("RGB", (256, 256), "black")
        ImageDraw.Draw(img).rectangle((20, 20, 94, 236), fill=fill)
        img.save(tmp_path / f"{name}.jpg")
    check = diagnose(tmp_path, query, {"white_extent": 0.9})
    assert check["enlargement"] == 4.5 and check["layout_similarity"] > SIMILAR
    img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "feature.jpg")
    assert diagnose(tmp_path, query, {"white_extent": 0.9})["layout_similarity"] < SIMILAR


def test_blank_ads_do_not_produce_nan(tmp_path):
    import numpy as np
    from PIL import Image

    from eval.layout import structure

    path = tmp_path / "flat.jpg"
    Image.new("RGB", (1600, 1600), "navy").save(path)
    assert np.array_equal(structure(path), np.zeros(64))


def test_phase_twenty_baseline_has_identical_inputs():
    baseline = read(HERE / "baselines/p19.json")
    candidate = read(HERE / "baselines/p20-isolated.json")
    assert candidate["profiles"] == ["p19/hybrid", "p20-isolated/hybrid"]
    assert candidate["evidence_sha256"][0] == baseline["evidence_sha256"][1]
    assert candidate["manifests"][0] == baseline["manifests"][1]
    a, b = [m["stamp"] for m in candidate["manifests"]]
    for field in ("suite", "gallery", "models", "adapter", "workers", "count"):
        assert a[field] == b[field]
    assert not b["dirty"]
    assert all(row["requests"] == 0 and row["success"] == 100 for row in candidate["overview"])
    assert all(check["n"] == 100 for check in candidate["pixels"])
