"""Project-local housekeeping. Preview by default, never read provider settings."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

if __package__:
    from . import report_bundle
else:
    import report_bundle

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
RETENTION = 30 * DAY
INTERVAL = 7 * DAY
CACHES = (".cache/uv", ".cache/npm", ".cache/clang", ".pytest_cache", ".ruff_cache")
SHOTS = ("scene", "white", "feature", "detail")
RUN = re.compile(r"run-[a-zA-Z0-9_.-]{1,60}")
LOCAL = re.compile(r"[a-f0-9]{32}")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def plain(root, path):
    """Reject redirects, including a symlink in a parent directory."""
    return path.is_relative_to(root) and path.resolve(strict=True) == path


def inventory(root, folder, *, cache=False):
    if not plain(root, folder) or not folder.is_dir() or folder.is_mount():
        return None
    items = {}
    device = root.stat().st_dev
    uv = cache and folder == root / ".cache/uv"
    for current, dirs, files in folder.walk(on_error=raise_error):
        for path in [current, *(current / n for n in dirs + files)]:
            s = path.lstat()
            if s.st_dev != device or path.name == ".env":
                return None
            # uv adds an empty Git marker to its sdist cache. Some wheels ship .keep.
            if path.name == ".git" and not (
                uv and path.match("sdists-v*/.git") and stat.S_ISREG(s.st_mode) and not s.st_size
            ):
                return None
            wheel = uv and path.is_relative_to(folder / "archive-v0")
            if path.name == ".keep" and not wheel:
                return None
            if (
                cache
                and not wheel
                and path.suffix in {".sqlite3", ".sqlite", ".db", ".npz", ".onnx"}
            ):
                return None
            if stat.S_ISLNK(s.st_mode):
                # uv links wheels inside its own cache. Never descend through them.
                if not uv or not path.resolve().is_relative_to(folder):
                    return None
            elif not (stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)):
                return None
            items[path] = (s.st_ino, s.st_mtime_ns, s.st_size, s.st_blocks * 512)
    return items


def raise_error(error):
    raise error


def size(items):
    return sum(info[3] for info in items.values())


def archive(root, paths):
    """Create a self-contained, read-back verified tar. Dedup only inside the archive."""
    dest = root / "runtime/archives"
    if dest.resolve() != dest:
        raise ValueError("归档路径存在链接")
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    checks, seen = {}, {}
    with tempfile.NamedTemporaryFile(dir=dest, prefix=".pending-") as tmp:
        with tarfile.open(fileobj=tmp, mode="w:gz", compresslevel=2) as out:
            for path in sorted(paths):
                name = path.relative_to(root).as_posix()
                if not plain(root, path) or not path.is_file():
                    raise ValueError(f"归档文件变动 {name}")
                sha = checks[name] = digest(path)
                item = out.gettarinfo(str(path), arcname=name)
                if sha in seen:
                    item.type, item.size, item.linkname = tarfile.LNKTYPE, 0, seen[sha]
                    out.addfile(item)
                else:
                    seen[sha] = name
                    with path.open("rb") as stream:
                        out.addfile(item, stream)
        tmp.flush()
        os.fsync(tmp.fileno())
        actual = {}
        with tarfile.open(tmp.name, "r:gz") as check:
            for item in check:
                if item.islnk():
                    actual[item.name] = actual[item.linkname]
                else:
                    with check.extractfile(item) as stream:
                        actual[item.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if not checks or actual != checks:
            raise ValueError("归档回读不一致，保留原文件")
        final = dest / f"storage-{time.time_ns()}.tar.gz"
        os.link(tmp.name, final)
    return final, checks


def read(path):
    return json.loads(path.read_text("utf-8"))


def eval_pictures(folder):
    """Trust only the exact output layout and digests of a sealed, successful offline run."""
    stamp = read(folder / "manifest.json")["stamp"]
    seal = read(folder / "complete.json")
    count, arms = stamp["count"], stamp["profiles"]
    if (
        not 1 <= count <= 100
        or not arms
        or len(arms) != len(set(arms))
        or not set(arms) <= {"hybrid", "visual"}
    ):
        return []
    if len(seal) != count * len(arms):
        return []
    pictures = []
    for arm in arms:
        for i in range(1, count + 1):
            case = folder / arm / f"P{i:03d}"
            result = case / "result.json"
            if digest(result) != seal.get(result.relative_to(folder).as_posix()):
                return []
            row = read(result)
            if row["ok"] is not True or row["calls"] != 0:
                return []
            for shot in SHOTS:
                image = case / f"{shot}.jpg"
                if digest(image) != row["shots"][shot]["sha256"]:
                    return []
                pictures.append(image)
    return pictures


def test_pictures(folder):
    info = read(folder / "verification.json")
    job = info.get("job_id", "")
    if (
        info.get("mode") != "local"
        or info.get("success") is not True
        or not LOCAL.fullmatch(job)
        or not (folder / "headphones.zip").is_file()
    ):
        return []
    names = ["cutout.png", *(f"{s}{v}.jpg" for s in SHOTS for v in ("", "-small"))]
    return [
        p
        for key in (job, "demo")
        for name in names
        if (p := folder / "jobs" / key / name).is_file()
    ]


def expired(root, cutoff):
    # Named baselines and old custom experiments are never selected by age.
    runs = root / "eval/runs"
    baselines = root / "eval/baselines"
    protected = set()
    if baselines.is_dir() and plain(root, baselines):
        for file in baselines.glob("*.json"):
            protected.add(file.stem)
            protected.update(RUN.findall(file.read_text("utf-8")))
    groups = defaultdict(list)
    for parent, pattern, seal in (
        (runs, RUN, "complete.json"),
        (root / "runtime/verification", LOCAL, "verification.json"),
    ):
        if not parent.is_dir() or not plain(root, parent):
            continue
        for folder in parent.iterdir():
            if not pattern.fullmatch(folder.name) or folder.is_symlink():
                continue
            if parent == runs and (
                folder.name in protected or not baselines.is_dir() or not plain(root, baselines)
            ):
                continue
            if not (folder / seal).is_file() or (folder / ".archived").exists():
                continue
            try:
                snapshot = inventory(root, folder)
                if not snapshot:
                    continue
                if parent == runs:
                    stamp = read(folder / "manifest.json")["stamp"]
                    group = (stamp["suite"], stamp["count"], tuple(stamp["profiles"]))
                else:
                    if read(folder / seal).get("mode") != "local":
                        continue
                    group = ("local",)
                groups[group].append(((folder / seal).stat().st_mtime_ns, folder, snapshot))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    for group in groups.values():
        # A broken or partial new run must never displace a usable previous one.
        if len(group) <= 2 or all(stamp >= cutoff for stamp, _, _ in group):
            continue
        retained = 0
        for _, folder, snapshot in sorted(group, reverse=True):
            try:
                files = eval_pictures(folder) if folder.parent == runs else test_pictures(folder)
                if not files:
                    continue
                if retained < 2:
                    retained += 1
                elif all(info[1] < cutoff for info in snapshot.values()):
                    yield folder, snapshot, files
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                print("跳过不完整的输出", folder.name)


def eligible(root, path, cutoff):
    """Only real files inside this checkout. A .keep on any ancestor pins its contents."""
    if not path.exists() or not plain(root, path):
        return False
    parent = path if path.is_dir() else path.parent
    while parent != root:
        if (parent / ".keep").exists() or parent.is_mount():
            return False
        parent = parent.parent
    return cutoff is None or path.stat().st_mtime_ns < cutoff


def unchanged(path, previous):
    # Reading a file to compare its digest can update its access time.
    current = path.lstat()
    return os.path.samestat(previous, current) and (
        current.st_mtime_ns == previous.st_mtime_ns
        and current.st_ctime_ns == previous.st_ctime_ns
        and current.st_size == previous.st_size
    )


def profiles(root):
    yield root / ".cache/mysql-preview-chrome"
    yield root / ".cache/peanut-v2-report-browser"
    yield from (root / ".cache/p14").glob("chrome-??????")
    verify = root / "runtime/verification"
    yield from verify.glob("*/web-??????/local-ui")
    yield from verify.glob("phase??-web-??????/local-ui")


def disposable_profile(folder, snapshot):
    # Only test Chromium profiles. Its own small caches have .db suffixes too.
    if not (folder / "Local State").is_file() or not (folder / "Default/Preferences").is_file():
        return False
    for p in snapshot:
        if p.name.startswith("Singleton") or p.suffix in {".sqlite3", ".sqlite", ".npz", ".onnx"}:
            return False
        if (
            p.suffix == ".db"
            and p.relative_to(folder).as_posix()
            not in {
                "Default/declarative_performance_observer.db",
                "Default/heavy_ad_intervention_opt_out.db",
            }
            and not p.match("GPUPersistentCache/GPUCache/*/cache.db")
        ):
            return False
    return True


def disposable_tree(root, folder, cutoff, apply, *, browser):
    if not eligible(root, folder, cutoff):
        return 0
    snapshot = inventory(root, folder, cache=not browser)
    if not snapshot or (cutoff is not None and any(v[1] >= cutoff for v in snapshot.values())):
        return 0
    if browser and not disposable_profile(folder, snapshot):
        return 0
    if apply:
        if (
            not shutil.rmtree.avoids_symlink_attacks
            or not eligible(root, folder, cutoff)
            or snapshot != inventory(root, folder, cache=not browser)
        ):
            raise RuntimeError(f"临时目录变动，停止清理 {folder}")
        shutil.rmtree(folder)
    return size(snapshot)


def redis_build(root, cutoff, apply):
    folder = root / ".cache/p15/redis-7.2.17"
    tar = folder.with_name(folder.name + ".tar.gz")
    if not eligible(root, folder, cutoff) or not eligible(root, tar, cutoff):
        return 0
    for binary in ("redis-cli", "redis-server"):
        live = root / ".cache/redis/bin" / binary
        staged = folder / "src" / binary
        if not (
            live.is_file()
            and staged.is_file()
            and os.access(live, os.X_OK)
            and plain(root, live)
            and plain(root, staged)
            and digest(live) == digest(staged)
        ):
            return 0
    # Same pinned source as scripts/install_redis.sh.
    expected = "07c679c013fd82513299733bddf91999bbbc830351ec9ea985a533b09a595d76"
    if not tar.is_file() or digest(tar) != expected:
        return 0
    amount = disposable_tree(root, folder, cutoff, apply, browser=False)
    if not amount:
        return 0
    amount += tar.stat().st_blocks * 512
    if apply and eligible(root, tar, cutoff) and digest(tar) == expected:
        tar.unlink()
    return amount


def link_duplicate(root, old, source, checksum, apply):
    # Both legacy imports and static previews require their original local relative paths.
    a, b = old.lstat(), source.lstat()
    if (
        not stat.S_ISREG(b.st_mode)
        or a.st_dev != b.st_dev
        or a.st_ino == b.st_ino
        or a.st_nlink != 1
        or (a.st_size, a.st_mode, a.st_uid, a.st_gid) != (b.st_size, b.st_mode, b.st_uid, b.st_gid)
        or digest(source) != checksum
    ):
        return 0
    if apply:
        with tempfile.TemporaryDirectory(dir=old.parent, prefix=".dedup-") as work:
            link = Path(work) / "image"
            os.link(source, link, follow_symlinks=False)
            if (
                not plain(root, old)
                or not plain(root, source)
                or not source.samefile(link)
                or not unchanged(old, a)
                or digest(link) != checksum
                or digest(old) != checksum
            ):
                raise RuntimeError("图片已改变，保留原图")
            os.replace(link, old)
    return a.st_blocks * 512


def dedup_images(root, cutoff, apply):
    runtime = root / "runtime"
    for old, current, is_cache in (
        (runtime / "catalog-preview/images", runtime / "catalog-preview-03/images", False),
        (runtime / "catalog-preview-02/images", runtime / "catalog-preview-03/images", False),
        (root / ".cache/pdd-02/images", runtime / "pdd-snacks-02/images", True),
    ):
        if not all(p.is_dir() and eligible(root, p, None) for p in (old, current)):
            continue
        sources = {
            p.stem: p
            for p in current.iterdir()
            if not p.is_symlink() and re.fullmatch(r"[0-9a-f]{64}\.(jpg|png|webp)", p.name)
        }
        count = amount = 0
        for p in old.iterdir():
            if (
                not re.fullmatch(r"[0-9a-f]{64}\.(img|jpg|png|webp)", p.name)
                or (p.suffix == ".img") != is_cache
                or not p.is_file()
                or p.is_symlink()
                or p.stat().st_nlink != 1
                or not eligible(root, p, cutoff)
            ):
                continue
            checksum = digest(p)
            source = sources.get(checksum)
            if (
                source is None
                or (not is_cache and p.name != source.name)
                or not eligible(root, source, cutoff)
            ):
                continue
            saved = link_duplicate(root, p, source, checksum, apply)
            if saved:
                count += 1
                amount += saved
        if count:
            print(f"同内容图片 {old.relative_to(root)}  {count} 张  {amount / 2**20:.1f} MiB")
            yield amount


def redundant_packages(root, cutoff, apply):
    for name in report_bundle.REPORTS:
        path = root / "eval/runs" / name / report_bundle.ZIP_NAME
        if not path.is_file() or not eligible(root, path, cutoff):
            continue
        try:
            before = path.lstat()
            files = report_bundle.sealed_members(root, name)
            snapshot = {p: p.lstat() for p in files.values()}
            if not report_bundle.matches(path, files):
                print("保留有差异的离线包", name)
                continue
            if apply:
                if (
                    not eligible(root, path, cutoff)
                    or not unchanged(path, before)
                    or any(not unchanged(p, state) for p, state in snapshot.items())
                ):
                    continue
                path.unlink()
            yield before.st_blocks * 512
        except (OSError, ValueError, KeyError, TypeError, BadZipFile, RuntimeError, zlib.error):
            print("离线包或来源核验失败，保留", name)


def artifacts(root, cutoff, apply):
    total = 0
    for label, amount in (
        (
            "测试浏览器",
            sum(disposable_tree(root, p, cutoff, apply, browser=True) for p in profiles(root)),
        ),
        ("Redis 构建副本", redis_build(root, cutoff, apply)),
        ("可重建的报告包", sum(redundant_packages(root, cutoff, apply))),
    ):
        if amount:
            print(f"{label}  {amount / 2**20:.1f} MiB")
            total += amount
    return total + sum(dedup_images(root, cutoff, apply))


def clean(root, *, apply=False, fresh=False, reviewed=False):
    cutoff = int((time.time() - RETENTION) * 1e9)
    total = artifacts(root, None if reviewed else cutoff, apply)
    if reviewed:
        print(f"{'已处理' if apply else '预览，不写入'} {total / 2**20:.1f} MiB")
        return
    for name in CACHES:
        folder = root / name
        if not folder.is_dir():
            continue
        records = inventory(root, folder, cache=True)
        if not records or (not fresh and any(info[1] >= cutoff for info in records.values())):
            continue
        if name == ".cache/uv" and any(
            p.is_symlink() and p.resolve().is_relative_to(folder)
            for p in (root / ".venv").rglob("*")
        ):
            print("虚拟环境依赖缓存，保留", name)
            continue
        print(f"缓存 {name}  {size(records) / 2**20:.1f} MiB")
        if apply:
            if (
                not shutil.rmtree.avoids_symlink_attacks
                or inventory(root, folder, cache=True) != records
            ):
                raise RuntimeError(f"缓存目录发生变化或系统不支持安全清理 {name}")
            shutil.rmtree(folder)
        total += size(records)

    selected = list(expired(root, cutoff))
    for folder, snapshot, files in selected:
        amount = sum(snapshot[p][3] for p in files)
        print(f"归档 {folder.relative_to(root)}  {amount / 2**20:.1f} MiB")
        total += amount
    if apply and selected:
        bundle, checks = archive(root, [p for _, _, files in selected for p in files])
        print("归档已核验", bundle.relative_to(root))
        for folder, snapshot, files in selected:
            if inventory(root, folder) != snapshot:
                print("跳过已变动目录", folder.name)
                continue
            with (folder / ".archived").open("x") as pointer:
                pointer.write(str(bundle.relative_to(root)) + "\n")
            for p in files:
                if not plain(root, p) or digest(p) != checks[p.relative_to(root).as_posix()]:
                    raise RuntimeError("文件已改变，保留剩余原件")
                p.unlink()
    print(f"{'处理范围' if apply else '预览，不写入'} {total / 2**20:.1f} MiB（未扣归档）")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="执行清理")
    mode.add_argument("--auto", action="store_true", help="每周至多执行一次")
    parser.add_argument("--fresh-caches", action="store_true", help="也选择近期构建缓存")
    parser.add_argument(
        "--reviewed",
        action="store_true",
        help="仅处理测试浏览器、Redis 构建副本、重复图及可重建的报告包，忽略保留期",
    )
    args = parser.parse_args()
    if (args.auto and (args.fresh_caches or args.reviewed)) or (
        args.reviewed and args.fresh_caches
    ):
        parser.error("自动清理、近期构建缓存和专项清理不能组合")
    with Path(__file__).open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("维护已在运行，跳过")
            return
        marker = ROOT / ".cache/storage-last"
        if args.auto and (
            marker.resolve() != marker
            or (marker.exists() and time.time() - marker.stat().st_mtime < INTERVAL)
        ):
            return
        clean(ROOT, apply=args.apply or args.auto, fresh=args.fresh_caches, reviewed=args.reviewed)
        if args.auto:
            marker.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=marker.parent, delete=False) as tmp:
                os.replace(tmp.name, marker)


if __name__ == "__main__":
    main()
