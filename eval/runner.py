"""Run paired or single-profile tests with immutable run IDs and resumable per-case outputs."""

import hashlib
import multiprocessing
import platform
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from tempfile import TemporaryDirectory

from .suite import FILES, ROOT, RUNS, RUNTIME, SNAP, SUITE, digest, load_cases, read, save

PROFILES = ("visual", "hybrid")


def location(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name) or name == "gallery":
        raise ValueError("运行编号只能包含字母、数字、点、下划线和短横线")
    return RUNS / name


def fingerprint(paths):
    state = hashlib.sha256()
    for path in sorted(paths):
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store":
            state.update(str(path.relative_to(ROOT)).encode() + b"\0" + digest(path).encode())
    return state.hexdigest()


def stamp(arms, workers, count):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    source = [p for d in ("app", "configs", "assets", "knowledge") for p in (ROOT / d).rglob("*")]
    harness = [ROOT / "eval" / (name + ".py") for name in ("suite", "engine", "runner")]
    return {
        "schema": 1,
        "suite": digest(SUITE),
        "gallery": {n: digest(SNAP / n) for n in FILES},
        "models": fingerprint([RUNTIME / "vision", *(RUNTIME / "models").rglob("*")]),
        "code": fingerprint([*source, ROOT / "uv.lock", ROOT / "pyproject.toml"]),
        "adapter": fingerprint([*harness, ROOT / "scripts/evaluate_retrieval.py"]),
        "git": git("rev-parse", "HEAD"),
        "dirty": bool(
            git(
                "status",
                "--porcelain",
                "--",
                "app",
                "assets",
                "configs",
                "knowledge",
                "uv.lock",
                "pyproject.toml",
                "scripts/evaluate_retrieval.py",
                "eval/suite.py",
                "eval/runner.py",
                "eval/engine.py",
                "eval/suites",
            )
        ),
        "host": [
            platform.system(),
            platform.release(),
            platform.machine(),
            platform.python_version(),
        ],
        "profiles": list(arms),
        "workers": workers,
        "count": count,
    }


def shard(args):
    from .engine import Benchmark

    root, arms, cases = args
    with TemporaryDirectory(prefix="mopian-eval-") as tmp:
        bench = Benchmark(tmp, arms)
        for i, case in cases:
            for arm in arms if i % 2 == 0 else arms[::-1]:
                dest = root / arm / case["id"]
                path = dest / "result.json"
                if path.exists():
                    row = read(path)
                    if row["case"] != case or row["arm"] != arm:
                        raise ValueError("断点与评估样本不一致")
                    continue
                row = bench.run(case, arm, dest)
                print(
                    case["id"],
                    case["category"],
                    arm,
                    row.get("error", "OK"),
                    row["elapsed"],
                    flush=True,
                )


def run(name, profiles, workers, count):
    cases = list(enumerate(load_cases()[:count]))
    root = location(name)
    info = stamp(profiles, workers, count)
    if root.exists():
        old = read(root / "manifest.json")
        if old["stamp"] != info:
            raise ValueError("运行配置或文件指纹变化，请使用新的运行编号")
    else:
        root.mkdir()
        save(root / "manifest.json", {"stamp": info, "started": datetime.now(UTC).isoformat()})
    begin = time.monotonic()
    # Alternate which arm runs first; balance order within each process, too.
    parts = [[] for _ in range(workers)]
    for i, case in cases:
        parts[i % workers].append((i // workers + i % workers, case))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(shard, [(root, profiles, part) for part in parts]))
    if stamp(profiles, workers, count) != info:
        raise RuntimeError("运行中输入、模型或源码发生变化")
    checksums = {
        str(p.relative_to(root)): digest(p)
        for arm in profiles
        for p in (root / arm).glob("*/result.json")
    }
    if len(checksums) != count * len(profiles):
        raise RuntimeError("缺少用例")
    seal = root / "complete.json"
    if seal.exists() and read(seal) != checksums:
        raise ValueError("已封存结果发生变化")
    save(seal, checksums)
    print("Completed", name, len(checksums), round(time.monotonic() - begin, 1), "s")
