import json
import os
import time
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts import report_bundle as bundle
from scripts import storage_cleanup as storage


def put(path, data=b"sample"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return path


def expire(root):
    then = time.time() - storage.RETENTION - storage.DAY
    for p in [*root.rglob("*"), root]:
        if not p.is_symlink():
            os.utime(p, (then, then))


def test_dedup_preserves_import_paths_and_skips_changed_files(tmp_path):
    root = tmp_path.resolve()
    name = sha256(b"sample").hexdigest() + ".jpg"
    canonical = put(root / "runtime/catalog-preview-03/images" / name)
    preview = put(root / "runtime/catalog-preview/images" / name)
    other = put(root / "runtime/catalog-preview-02/images" / name, b"different")
    data = put(root / "runtime/pdd-snacks-02/images" / name)
    cache = put(root / ".cache/pdd-02/images" / ("1" * 64 + ".img"))
    unique = put(cache.parent / ("2" * 64 + ".img"), b"unpublished")
    marker = put(preview.parent.parent / ".keep")
    storage.clean(root, apply=True)
    assert not cache.samefile(data)
    expire(root)
    storage.clean(root)
    assert not cache.samefile(data)
    storage.clean(root, apply=True)
    assert not preview.samefile(canonical)
    assert cache.samefile(data)
    assert unique.read_bytes() == b"unpublished"
    assert other.read_bytes() == b"different"
    marker.unlink()
    storage.clean(root, apply=True)
    assert preview.samefile(canonical) and not preview.is_symlink()
    assert sum(storage.dedup_images(root, None, True)) == 0


def test_hardlink_failure_preserves_source_and_preview(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    name = sha256(b"sample").hexdigest() + ".jpg"
    a = put(root / "runtime/catalog-preview-03/images" / name)
    b = put(root / "runtime/catalog-preview/images" / name)

    def fail(*args, **kwargs):
        raise OSError("unsupported")

    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError):
        storage.clean(root, apply=True, reviewed=True)
    assert a.read_bytes() == b.read_bytes() == b"sample"
    assert not a.samefile(b)


def test_remove_only_inactive_test_profiles(tmp_path):
    root = tmp_path.resolve()
    removable = root / "runtime/verification/old/web-abcdef/local-ui"
    active = root / ".cache/p14/chrome-ABC123"
    pinned = root / ".cache/mysql-preview-chrome"
    unsafe = root / ".cache/peanut-v2-report-browser"
    user = root / "runtime/jobs/demo/local-ui"
    for p in (removable, active, pinned, unsafe, user):
        put(p / "Local State")
        put(p / "Default/Preferences")
        put(p / "Default/heavy_ad_intervention_opt_out.db")
    put(active / "SingletonLock")
    put(pinned / ".keep")
    put(unsafe / "custom.db")
    redirect = root / ".cache/p14/chrome-ABC456"
    redirect.symlink_to(user)
    expire(root)
    storage.clean(root)
    assert removable.exists()
    storage.clean(root, apply=True)
    assert not removable.exists()
    assert all(p.exists() for p in (active, pinned, unsafe, user, redirect))


def test_redis_keep_live_and_do_not_trust_changed_build(tmp_path):
    root = tmp_path.resolve()
    base = root / ".cache/p15/redis-7.2.17"
    tar = put(base.with_name(base.name + ".tar.gz"), b"not the released archive")
    for exe in ("redis-server", "redis-cli"):
        put(base / "src" / exe)
        put(root / ".cache/redis/bin" / exe).chmod(0o755)
    storage.clean(root, apply=True, reviewed=True)
    assert tar.exists() and base.exists() and (root / ".cache/redis/bin/redis-server").exists()


def data(root):
    run = root / "eval/runs/marketing-release"
    prior = run.parent / "copy-final"
    put(run / "report.html")
    put(run / "summary.json")
    manifest = put(run / "manifest.json", {})
    keys = [f"B{i:03d}" for i in range(1, 43)]
    rows = put(run / "compare.json", [{"id": k} for k in keys])
    put(
        root / "eval/baselines/marketing-42.json",
        {
            "run": run.name,
            "baseline": prior.name,
            "manifest_sha256": bundle.sha(manifest),
            "pairs_sha256": bundle.sha(rows),
            "extra": [{"id": keys[0], "kind": "scene"}],
        },
    )
    put(run / "contexts/B001/scene.jpg")
    for k in keys:
        for view in bundle.VIEWS:
            for folder in (run, prior):
                put(folder / k / (view + ".jpg"), f"{folder.name}-{k}-{view}".encode())
    files = bundle.sealed_members(root, run.name)
    return run, files, bundle.export(run / bundle.ZIP_NAME, files)


def test_rebuild_zip_and_keep_user_export(tmp_path):
    root = tmp_path.resolve()
    run, files, old = data(root)
    export = bundle.export(root / "runtime/exports/marketing-release.zip", files)
    assert bundle.sha(old) == bundle.sha(export)
    with ZipFile(export) as z:
        assert len(z.namelist()) == 340
        assert z.read("copy-final/B042/scene.jpg") == b"copy-final-B042-scene"
        assert z.read("comparison/contexts/B001/scene.jpg") == b"sample"
    storage.clean(root, apply=True)
    assert old.exists()
    expire(root)
    storage.clean(root)
    assert old.exists()
    storage.clean(root, apply=True)
    assert not old.exists() and export.exists()
    assert bundle.export(export, bundle.sealed_members(root, run.name)) == export
    assert (run / "report.html").exists()


def test_refuse_unrecoverable_packages(tmp_path):
    root = tmp_path.resolve()
    run, files, old = data(root)
    photo = run / "B002/white.jpg"
    saved = photo.read_bytes()
    photo.write_bytes(b"!" * len(saved))
    storage.clean(root, apply=True, reviewed=True)
    assert old.exists()
    photo.unlink()
    storage.clean(root, apply=True, reviewed=True)
    assert old.exists()
    photo.write_bytes(saved)
    with ZipFile(old, "a") as z:
        z.writestr("extra.txt", b"keep")
    storage.clean(root, apply=True, reviewed=True)
    assert old.exists() and not bundle.matches(old, files)
    with pytest.raises(FileExistsError):
        bundle.export(old, files)
    old.write_bytes(b"broken")
    storage.clean(root, apply=True, reviewed=True)
    assert old.read_bytes() == b"broken"


def test_auto_disallows_reviewed_override(monkeypatch):
    monkeypatch.setattr("sys.argv", ["cleanup", "--auto", "--reviewed"])
    with pytest.raises(SystemExit):
        storage.main()
