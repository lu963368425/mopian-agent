"""P9/P10/P11/P12/P13 配对离线回归。每版在各自的源码快照中启动，保持全部产品与盲测排除条件。"""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from app.application.retrieval import feed
from app.infrastructure.vector.semantic_index import SemanticIndex

from . import engine
from .blind import BlindHoldout, load_blind
from .contracts import verify_hits
from .marketing import stamp
from .multichannel import OUTPUT, identity
from .suite import RUNS, digest, load_cases, products, read, save
from .trial import EXPANDED


def capture(model, head, image, plan, work, out):
    scored = engine_score(model, head, image, plan, work, out)
    for key in scored:
        with Image.open(out / f"{key}.jpg") as shot:
            shot.thumbnail((320, 320), Image.Resampling.LANCZOS)
            shot.save(out / f"{key}-small.jpg", quality=87)
    m = plan.marketing
    save(
        out / "delivery.json",
        {
            "copy": {k.kind.value: k.text.model_dump() if k.text else None for k in plan.shots},
            "facts": m.selling.facts if m and m.selling else [],
            "choice": m.selling.choice if m and m.selling else "",
            **(
                {
                    "director": plan.production.director.model_dump(mode="json"),
                    "selected_layouts": {
                        k: rows[0].title for k, rows in plan.production.candidates.items() if rows
                    },
                    "anchors": m.editorial.anchors if m and m.editorial else {},
                    "selling_primary": m.selling.primary if m and m.selling else "",
                    "reviewed": len(m.selling.voices) if m and m.selling else 0,
                }
                if getattr(plan.production, "director", None)
                else {}
            ),
            "source": plan.source.upload_sha256,
            "checks": {k.value: v.source_match for k, v in plan.checks.items()},
            "size": list(image.size),
            "enhancement": plan.profile.enhancement,
            "creative": plan.creative.source if plan.creative else "",
            "frames": {
                k: getattr(plan.creative.story, k).model_dump(mode="json")
                for k in ("scene", "detail", "feature")
            }
            if plan.creative
            else {},
        },
    )
    return scored


engine_score = engine.score_outputs


def shard(job):
    dest, cases = job
    with (
        TemporaryDirectory() as tmp,
        patch.object(feed, "LIVE", Path(tmp) / "no-feed.json"),
        patch.object(engine, "SNAP", EXPANDED),
        patch.object(
            engine,
            "SemanticIndex",
            partial(SemanticIndex, multichannel=True, multi_cache=OUTPUT / "vectors.npz"),
        ),
        patch.object(engine, "score_outputs", capture),
    ):
        bench = engine.Benchmark(tmp, ["hybrid"])
        studio, hold, route = bench.arms["hybrid"]
        index = hold.source
        with index.connect() as db:
            metadata = {
                i: (s, k, c)
                for i, s, k, c in db.execute(
                    "SELECT id,space,product_id,category FROM media WHERE demo=0"
                )
            }
        for case in cases:
            if case["id"].startswith("B") and not isinstance(hold, BlindHoldout):
                hold = BlindHoldout(index, products(index))
                studio.library.index = hold
                bench.arms["hybrid"] = (studio, hold, route)
            folder = dest / case["id"]
            result = folder / "result.json"
            row = (
                read(result)
                if result.exists() and read(result)["ok"]
                else bench.run(case, "hybrid", folder, supervisor=dest.name in ("p12", "p13"))
            )
            if (
                not row["ok"]
                or row["case"] != case
                or row["calls"]
                or any("rrf+" not in h["encoder"] for s in ("subject", "design") for h in row[s])
            ):
                raise ValueError("不完整的回归结果 " + case["id"])
            if dest.name in ("p12", "p13"):
                verify_team(row)
            verify_hits(row, hold, metadata)
            print(case["id"], row["identified"], row["elapsed"], flush=True)


def verify_team(row):
    from collections import Counter

    from app.application.agents.supervisor import LIMITS, OWNER
    from app.domain.execution import RunAudit

    audit = RunAudit.model_validate(row["execution"])
    events = audit.delegations
    counts = Counter(e.agent for e in events)
    if (
        set(counts) != set(LIMITS)
        or audit.requests
        or audit.images
        or audit.guards
        or audit.blocked
        or any(e.agent != OWNER[e.tool] or e.status == "failed" for e in events)
        or any(audit.agents[k].steps != v or v > LIMITS[k].steps for k, v in counts.items())
        or events[-1].tool != "check_delivery"
        or not {"search_subjects", "search_designs", "analyze_references"} <= set(audit.tools)
    ):
        raise ValueError("角色执行记录不完整 " + row["case"]["id"])


def version(name):
    code = stamp()
    if name in ("p12", "p13"):
        for file in ("configs/agents.toml", "eval/engine.py", "eval/p10.py"):
            code[file] = digest(Path(__file__).resolve().parents[1] / file)
    return code


def run(name, workers):
    dest = RUNS / (name if name in ("p11", "p12", "p13") else "p10") / name
    dest.mkdir(exist_ok=True, parents=True)
    inputs = identity()
    if any(
        inputs["gallery"] != read(RUNS / arm / "manifest.json")["stamp"]["gallery"]
        for arm in ("dev-p21", "blind-p21")
    ):
        raise ValueError("图库与 P21 不一致")
    inputs.update(code=version(name), vectors=digest(OUTPUT / "vectors.npz"))
    if name in ("p11", "p12", "p13"):
        old = {"p13": "p12", "p12": "p11", "p11": "p10"}[name]
        baseline = read(RUNS / old / old / "inputs.json")
        if any(inputs[k] != baseline[k] for k in ("gallery", "suites", "prompt", "vectors")):
            raise ValueError("对照组与本次输入不匹配")
    manifest = dest / "inputs.json"
    if manifest.exists() and read(manifest) != inputs:
        raise ValueError("输入已变更，不能复用旧评测")
    save(manifest, inputs)
    cases = load_cases() + load_blind()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(shard, [(dest, cases[i::workers]) for i in range(workers)]))
    if version(name) != inputs["code"] or identity()["gallery"] != inputs["gallery"]:
        raise ValueError("执行期间输入发生变化")
    save(
        dest / "manifest.json",
        {
            c["id"]: {f: digest(dest / c["id"] / f) for f in ("result.json", "delivery.json")}
            for c in cases
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=["p9", "p10", "p11", "p12", "p13"])
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = cli.parse_args()
    run(args.name, args.workers)
