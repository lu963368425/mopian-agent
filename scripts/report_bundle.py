"""Repackage a local marketing report without running inference or changing its evidence."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    "marketing-release": ("marketing-42.json", "copy-final"),
    "ad-verified": ("ad-copy-42.json", "marketing-release"),
}
VIEWS = ("scene", "feature", "detail", "white")
ZIP_NAME = "marketing-comparison.zip"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def members(folder, baseline, keys, extra):
    """The extracted report uses ../<baseline> links for its before images."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", baseline.name) or baseline.parent != folder.parent:
        raise ValueError("对照目录无效")
    files = {}

    def add(base, item):
        path = base / item
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"报告来源无效 {path}")
        prefix = "comparison" if base == folder else baseline.name
        files[f"{prefix}/{item}"] = path

    for name in ("report.html", "summary.json", "compare.json"):
        add(folder, name)
    if len(set(keys)) != len(keys) or any(not re.fullmatch(r"B[0-9]{3}", k) for k in keys):
        raise ValueError("样本编号无效")
    for key, kind in extra.items():
        if key not in keys or kind not in VIEWS:
            raise ValueError("受众对照图编号无效")
        add(folder, f"contexts/{key}/{kind}.jpg")
    for key in keys:
        for base in (folder, baseline):
            for kind in VIEWS:
                add(base, f"{key}/{kind}.jpg")
    return files


def sealed_members(root, name):
    filename, previous = REPORTS[name]
    folder = root / "eval/runs" / name
    proof = root / "eval/baselines" / filename
    if proof.resolve(strict=True) != proof or folder.resolve(strict=True) != folder:
        raise ValueError("拒绝重定向的评测目录")
    stamp = json.loads(proof.read_text("utf-8"))
    if (
        stamp["run"] != name
        or stamp["baseline"] != previous
        or sha(folder / "manifest.json") != stamp["manifest_sha256"]
        or sha(folder / "compare.json") != stamp["pairs_sha256"]
    ):
        raise ValueError("评测与基线不匹配")
    rows = json.loads((folder / "compare.json").read_text("utf-8"))
    keys = [row["id"] for row in rows]
    if len(keys) != 42:
        raise ValueError("缺少 42 款对比数据")
    extra = {row["id"]: row["kind"] for row in stamp.get("extra", [])}
    return members(folder, folder.parent / previous, keys, extra)


def matches(bundle, files):
    # Never extract an untrusted archive. Reject extra, missing, repeated or changed entries.
    with ZipFile(bundle) as z:
        if (
            z.comment
            or len(z.infolist()) != len(files)
            or set(z.namelist()) != set(files)
            or any(item.comment for item in z.infolist())
        ):
            return False
        for name, path in files.items():
            if (
                path.resolve(strict=True) != path
                or path.stat().st_size != z.getinfo(name).file_size
            ):
                return False
            with z.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha(path):
                    return False
    return True


def export(target, files):
    """Publish only complete ZIPs and never overwrite a different user export."""
    if target.parent.resolve() != target.parent or target.is_symlink():
        raise ValueError("导出路径含符号链接")
    if target.exists():
        if matches(target, files):
            return target
        raise FileExistsError(f"已有其他内容，请先移动文件 {target}")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=2) as z:
            for name, path in files.items():
                z.write(path, name)
        temp.flush()
        os.fsync(temp.fileno())
        if not matches(temp.name, files):
            raise ValueError("导出校验失败")
        os.link(temp.name, target)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=REPORTS)
    cli.add_argument("--out-dir", type=Path, default=ROOT / "runtime/exports")
    args = cli.parse_args()
    destination = args.out_dir.absolute() / f"{args.name}.zip"
    print(export(destination, sealed_members(ROOT, args.name)))
