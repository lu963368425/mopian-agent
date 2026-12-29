"""Offline P21 adapter. Preserves the sealed engine used to produce the P20 baseline."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .blind import BLIND, BlindHoldout, load_blind
from .runner import location, stamp
from .suite import FILES, ROOT, RUNS, SNAP, SUITE, digest, load_cases, read, save

EXPANDED = RUNS / "p21-gallery"


def signature(snapshot, blind, workers):
    cases = load_blind() if blind else load_cases()
    info = stamp(["hybrid"], workers, len(cases))
    info.update(
        gallery={n: digest(snapshot / n) for n in FILES},
        suite=digest(BLIND if blind else SUITE),
        trial=[digest(ROOT / "eval" / f) for f in ("blind.py", "trial.py")],
    )
    return info


def shard(job):
    from . import engine

    folder, snapshot, blind, cases = job
    # Scope bindings to a dedicated process. Benchmark itself still uses the real production tools.
    with (
        patch.object(engine, "SNAP", snapshot),
        patch.object(engine, "Holdout", BlindHoldout if blind else engine.Holdout),
        TemporaryDirectory() as scratch,
    ):
        bench = engine.Benchmark(scratch, ["hybrid"])
        score = engine.score_outputs
        for case in cases:
            dest = folder / "hybrid" / case["id"]
            result = dest / "result.json"
            if result.exists():
                if read(result)["case"] != case:
                    raise ValueError("断点不匹配")
                continue
            extra = {}

            def observe(model, head, image, plan, work, out, extra=extra):
                review = getattr(plan, "commercial_review", None)
                if review:
                    extra["commercial"] = review.model_dump(mode="json")
                return score(model, head, image, plan, work, out)

            with patch.object(engine, "score_outputs", observe):
                row = bench.run(case, "hybrid", dest)
            if extra:
                save(result, {**row, **extra})
            print(case["id"], "done", flush=True)


def run(name, *, expanded=False, blind=True, workers=4):
    cases = load_blind() if blind else load_cases()
    snapshot = EXPANDED if expanded else SNAP
    info = signature(snapshot, blind, workers)
    folder = location(name)
    if folder.exists():
        if read(folder / "manifest.json")["stamp"] != info:
            raise ValueError("输入已变更")
    else:
        folder.mkdir()
        save(folder / "manifest.json", {"stamp": info, "started": datetime.now(UTC).isoformat()})
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(
            pool.map(shard, [(folder, snapshot, blind, cases[i::workers]) for i in range(workers)])
        )
    if signature(snapshot, blind, workers) != info:
        raise RuntimeError("运行期间文件变更")
    seal = folder / "complete.json"
    checksums = {
        f"hybrid/{c['id']}/result.json": digest(folder / "hybrid" / c["id"] / "result.json")
        for c in cases
    }
    if seal.exists() and read(seal) != checksums:
        raise ValueError("封存结果已变更")
    save(seal, checksums)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--expanded", action="store_true")
    cli.add_argument("--development", action="store_true")
    args = cli.parse_args()
    run(args.name, expanded=args.expanded, blind=not args.development)
