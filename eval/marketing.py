"""Replay the locked 42 cases and capture actual ranked proposals without changing rendering."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .blind import BLIND, BlindHoldout, load_blind
from .suite import FILES, PROMPT, ROOT, RUNS, digest, read, save
from .trial import EXPANDED

BASE = RUNS / "copy-final"


def stamp():
    return {
        str(p.relative_to(ROOT)): digest(p)
        for p in (
            BLIND,
            *(EXPANDED / name for name in FILES),
            ROOT / "knowledge/marketing.toml",
            ROOT / "knowledge/editorial.toml",
            ROOT / "knowledge/selling.toml",
            ROOT / "knowledge/buyer_topics.toml",
            ROOT / "knowledge/product_sources.jsonl",
            ROOT / "knowledge/product_feed.json",
            ROOT / "configs/product_feeds.json",
            *sorted((ROOT / "knowledge").glob("product_catalog.jsonl")),
            ROOT / "knowledge/ad_cases.json",
            ROOT / "configs/prompts.toml",
            *sorted((ROOT / "app").rglob("*.py")),
        )
    }


def record(selection):
    return [
        {
            "audience": g.intent.audience,
            "pain": g.intent.pain,
            "emotion": g.intent.emotion,
            "source": g.source,
            "case_id": g.case,
            "review": g.review,
            "written": list(g.written),
            "scores": g.scores,
            "score": g.score,
            "copy": {k: v.model_dump() for k, v in g.copy.items()},
        }
        for g in selection.ranked
    ]


# 额外情境测试只替换需求，不参与 42 款的统计和选稿。
CONTEXTS = {
    "B004": "面向周末出游的人，想腾出手拍照。",
    "B026": "给喜欢在宿舍和朋友组队的玩家，想强调一起开黑的默契。",
    "B020": "给爱看展拍照的顾客，周末出游用。",
    "B002": "给喜欢对镜自拍的人，想让照片更有个性。",
}


def shard(args):
    from app.application.agents import agent
    from app.application.design.marketing import plan_copy
    from app.application.retrieval import feed

    from . import engine

    cases, folder, prompts = args
    with (
        TemporaryDirectory() as scratch,
        patch.object(feed, "LIVE", Path(scratch) / "no-live-feed.json"),
        patch.object(engine, "SNAP", EXPANDED),
        patch.object(engine, "Holdout", BlindHoldout),
    ):
        bench = engine.Benchmark(scratch, ["hybrid"])
        score = engine.score_outputs

        def observe(*args, **kwargs):
            selection = plan_copy(*args, **kwargs)
            captured["ranked"] = record(selection)
            return selection

        def capture(model, head, image, plan, work, out):
            if plan.commercial_review:
                captured["campaign"] = plan.commercial_review.model_dump(mode="json")
            captured["strategy"] = plan.marketing.model_dump(mode="json")
            captured["steps"] = [s.tool for s in plan.production.steps]
            captured["art"] = {
                k: [
                    {
                        "title": r.title,
                        "metrics": r.metrics,
                        "finish": r.treatment.finish if r.treatment else "classic",
                        "score": r.score,
                    }
                    for r in rows
                ]
                for k, rows in plan.production.candidates.items()
            }
            captured["safety"] = {k: check.source_match for k, check in plan.checks.items()}
            save(
                out / "copy.json",
                {s.kind.value: s.text.model_dump() if s.text else None for s in plan.shots},
            )
            save(out / "profile.json", plan.profile.model_dump(mode="json"))
            save(out / "marketing.json", captured)
            return score(model, head, image, plan, work, out)

        with (
            patch.object(engine, "score_outputs", capture),
            patch.object(agent, "plan_copy", observe),
        ):
            for case in cases:
                dest = folder / case["id"]
                captured = {}
                if (dest / "result.json").exists() and read(dest / "result.json")["ok"]:
                    continue
                with patch.object(engine, "PROMPT", prompts.get(case["id"], PROMPT)):
                    row = bench.run(case, "hybrid", dest)
                print(case["id"], "done" if row["ok"] else row["error"], flush=True)


def run(folder, workers, *, contexts=False):
    cases = [c for c in load_blind() if not contexts or c["id"] in CONTEXTS]
    prompts = {k: PROMPT + v for k, v in CONTEXTS.items()} if contexts else {}
    expected = {**stamp(), "prompts": prompts} if contexts else stamp()
    folder.mkdir(exist_ok=True)
    path = folder / "manifest.json"
    if path.exists() and read(path)["stamp"] != expected:
        raise ValueError("断点与当前代码或图库不匹配，请使用新的运行目录")
    if not path.exists():
        if any(folder.iterdir()):
            raise ValueError("保留原有评估，请使用新目录")
        save(path, {"stamp": expected, "prompt": PROMPT})
    for case in cases:
        previous = read(BASE / case["id"] / "result.json")
        if previous["case"] != case or not previous["ok"] or previous["calls"]:
            raise ValueError(case["id"] + " 上一版不可比较")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(shard, [(cases[i::workers], folder, prompts) for i in range(workers)]))
    if ({**stamp(), "prompts": prompts} if contexts else stamp()) != expected:
        raise RuntimeError("评估期间代码或快照有改动")
    if not all(read(folder / c["id"] / "result.json")["ok"] for c in cases):
        raise RuntimeError("有商品未成功交付，请核对失败记录")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--contexts", action="store_true")
    args = cli.parse_args()
    if not args.name.replace("-", "").isalnum():
        cli.error("请使用独立的评估名称")
    run(RUNS / args.name, args.workers, contexts=args.contexts)
