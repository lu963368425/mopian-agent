import json
import os
import sys
import tarfile
import time

import pytest

from scripts import storage_cleanup as storage


def put(path, value=b"image"):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    return path


def age(path, days):
    when = time.time() - days * storage.DAY
    for p in [*path.rglob("*"), path]:
        if not p.is_symlink():
            os.utime(p, (when, when))


def batch(root, name, days):
    (root / "eval/baselines").mkdir(parents=True, exist_ok=True)
    path = root / "eval/runs" / name
    put(path / "manifest.json", {"stamp": {"count": 1, "profiles": ["visual"], "suite": "one"}})
    row = {"ok": True, "calls": 0, "shots": {}}
    case = path / "visual/P001"
    for view in storage.SHOTS:
        photo = put(case / (view + ".jpg"), view.encode())
        row["shots"][view] = {"sha256": storage.digest(photo)}
    data = put(case / "result.json", row)
    put(path / "complete.json", {"visual/P001/result.json": storage.digest(data)})
    age(path, days)
    return path


def test_cache_preview_age_and_scope(tmp_path):
    caches = [put(tmp_path / name / "old") for name in storage.CACHES]
    kept = [
        put(tmp_path / name / "item")
        for name in (
            ".cache/node",
            ".cache/redis",
            "runtime/models",
            "runtime/jobs",
            "runtime/mysql",
            "eval/runs/multichannel",
            "runtime/backups",
        )
    ]
    age(tmp_path, 45)
    put(tmp_path / ".cache/npm/changed")
    put(tmp_path / ".cache/clang/.keep")
    storage.clean(tmp_path)
    assert all(x.exists() for x in caches)
    assert not (tmp_path / "runtime/archives").exists()
    storage.clean(tmp_path, apply=True)
    assert [x.exists() for x in caches] == [False, True, True, False, False]
    storage.clean(tmp_path, apply=True, fresh=True)
    assert all(x.exists() for x in kept) and caches[2].exists()


def test_refuse_redirect_or_venv_link(tmp_path):
    actual = put(tmp_path / "runtime/jobs/x")
    wheel = put(tmp_path / ".cache/uv/archive-v0/lib")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv/module").symlink_to(wheel)
    (tmp_path / ".cache/npm").symlink_to(actual.parent)
    (tmp_path / ".ruff_cache").mkdir()
    (tmp_path / ".ruff_cache/link").symlink_to(actual.parent)
    storage.clean(tmp_path, apply=True, fresh=True)
    assert actual.exists() and wheel.exists()
    assert (tmp_path / ".cache/npm").is_symlink() and (tmp_path / ".ruff_cache/link").is_symlink()


def test_preserve_baselines_keep_two_and_round_trip(tmp_path):
    left, right, old, oldest = [batch(tmp_path, f"run-{n}", 40 + n) for n in range(4)]
    fixed = batch(tmp_path, "run-fixed", 80)
    put(tmp_path / "eval/baselines/stage.json", {"profiles": ["run-fixed/visual"]})
    pinned = batch(tmp_path, "run-pinned", 88)
    put(pinned / ".keep")
    manual = batch(tmp_path, "p19", 90)
    broken = batch(tmp_path, "run-broken", 99)
    put(broken / "visual/P001/white.jpg", b"diff")
    age(broken, 99)
    storage.clean(tmp_path, apply=True)
    for path in (left, right, fixed, pinned, manual, broken):
        assert len(list(path.rglob("*.jpg"))) == 4
    for path in (old, oldest):
        assert not list(path.rglob("*.jpg"))
        assert (path / "visual/P001/result.json").exists()
    bundle = tmp_path / (old / ".archived").read_text().strip()
    with tarfile.open(bundle) as tar:
        assert sum(x.islnk() for x in tar) == 4
        tar.extractall(tmp_path / "restore", filter="data")
    assert (tmp_path / "restore/eval/runs/run-3/visual/P001/white.jpg").read_bytes() == b"white"
    storage.clean(tmp_path, apply=True)
    assert list(bundle.parent.iterdir()) == [bundle]


def test_local_only_and_archive_failure(tmp_path, monkeypatch):
    photos = []
    for n in range(4):
        path = tmp_path / "runtime/verification" / f"{n:032x}"
        key = "a" * 32
        put(
            path / "verification.json",
            {"mode": "live" if n == 3 else "local", "job_id": key, "success": True},
        )
        put(path / "headphones.zip")
        put(path / "studio.sqlite3")
        photos.append(put(path / "jobs" / key / "scene.jpg"))
        age(path, 32 + n)
    with monkeypatch.context() as m:

        def fail(*args):
            raise OSError("disk full")

        m.setattr(storage, "archive", fail)
        with pytest.raises(OSError):
            storage.clean(tmp_path, apply=True)
        assert all(x.exists() for x in photos)
    storage.clean(tmp_path, apply=True)
    assert [x.exists() for x in photos] == [True, True, False, True]
    assert len(list(tmp_path.rglob("studio.sqlite3"))) == 4


def test_bad_new_run_cannot_displace_previous_valid_run(tmp_path):
    previous = batch(tmp_path, "run-previous", 50)
    batch(tmp_path, "run-current", 45)
    corrupt = batch(tmp_path, "run-invalid", 41)
    put(corrupt / "complete.json", {})
    age(corrupt, 41)
    storage.clean(tmp_path, apply=True)
    assert len(storage.eval_pictures(previous)) == 4
    assert not (tmp_path / "runtime/archives").exists()


def test_automatic_throttle_and_no_fresh_override(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["cleanup", "--auto"])
    storage.main()
    cache = put(tmp_path / ".cache/npm/foo")
    age(cache.parent, 80)
    storage.main()
    assert cache.exists()
    age(tmp_path / ".cache", 8)
    age(cache.parent, 80)
    storage.main()
    assert not cache.exists()
    monkeypatch.setattr(sys, "argv", ["cleanup", "--auto", "--fresh-caches"])
    with pytest.raises(SystemExit):
        storage.main()
