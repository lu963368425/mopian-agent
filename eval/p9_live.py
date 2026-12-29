"""同一份小图走完整主 Agent。默认只验证配置，实测独占输出目录，最多一张背景。"""

import argparse
import asyncio
import shutil
import sqlite3
from dataclasses import replace
from tempfile import TemporaryDirectory
from time import perf_counter

from app.application.agents.main_agent import run_agent
from app.application.workflows.activity import RunTrace
from app.application.workflows.turn import ProductTurn
from app.domain.execution import Limits
from app.infrastructure.config import MarketSettings, QueueConfig, Settings, TraceConfig
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.vision.local import decode

from . import live
from .suite import RUNS, RUNTIME, digest, save

ROOT = RUNS / "p9"
PROMPT = "帮我根据这个商品制作一组设计图，设计图要高端，文案要高端"
SOURCE = "1a0c2b90b3f85d8d9d1d255d97bf05fcbd5b01d1a76194413234efe44f0dc2ac"


class Trace(RunTrace):
    def emit(self, kind, **fields):
        super().emit(kind, **fields)
        if kind == "TOOL_CALL_RESULT":
            print(fields["name"], fields["elapsed_ms"], fields.get("detail", ""), flush=True)


def trial(tmp, mode, *, destination=None):
    src = ROOT / "before/cutout.png"
    if digest(src) != SOURCE:
        raise ValueError("同图校验失败")
    path = RUNTIME / "visual-library.sqlite3"
    with (
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db,
        sqlite3.connect(tmp / path.name) as dst,
    ):
        db.backup(dst)
    for name in ("semantic-v1.npz", "multichannel-v1.npz", "design-ocr-v1.json"):
        shutil.copyfile(RUNTIME / name, tmp / name)
    cfg = replace(
        Settings.load(),
        data=tmp,
        queue=QueueConfig(),
        tracing=TraceConfig(),
        market_ingest=(),
        mysql_ingest=False,
        markets=MarketSettings(),
        edit_feature=False,
        edit_url="",
        edit_model="",
        edit_key="",
        use_legacy=False,
        limits=Limits(requests=16, images=1),
    )
    local = mode == "smoke"
    route = ModelRegistry(cfg).combine(
        *(("local", "local", "local") if local else ("deepseek", "image", "auto"))
    )
    dest = tmp / "smoke" if local else (destination or ROOT / "after")
    provider = live.CalibrationProvider(
        ModelRegistry(cfg).combine("deepseek", "image", "auto").settings,
        None if local or mode == "check" else dest,
    )
    if not provider.can_plan_ads or not cfg.multichannel or not cfg.semantic_search:
        raise RuntimeError("当前配置未启用 P8 或多路检索")
    if local:
        from app.composition import Studio

        studio = Studio(cfg)
    else:
        studio = live.Trial(cfg, provider=provider)
    trace = Trace(None)
    turn = ProductTurn(studio, trace, [], PROMPT, decode(src.read_bytes()), None, route, True)
    turn.folder = tmp / "scratch"
    turn.folder.mkdir()
    print(trace.selection, turn.search_mode, turn.discovery, flush=True)
    if mode == "check":
        return
    dest.mkdir(exist_ok=False)
    start = perf_counter()
    try:
        asyncio.run(run_agent(turn))
        elapsed = perf_counter() - start
        job = studio.store.get(turn.job_id)
        if job["state"] != "done":
            raise RuntimeError("未交付")
        plan = job["plan"]
        folder = studio.store.workdir(turn.job_id)
        for item in folder.iterdir():
            if item.suffix == ".jpg" or item.name in {"background.png", "cutout.png"}:
                shutil.copyfile(item, dest / item.name)
        save(dest / "plan.json", plan.model_dump(mode="json"))
        save(
            dest / "trial.json",
            {
                "elapsed": elapsed,
                "sha256": SOURCE,
                "prompt": PROMPT,
                "support": list(getattr(turn.semantic_query, "support", ())),
                "category": turn.profile.category,
            },
        )
        print(
            "耗时",
            elapsed,
            plan.profile.enhancement,
            plan.marketing.selling.note if plan.marketing and plan.marketing.selling else "",
        )
        print([s.text for s in plan.shots])
        trace.finish()
    finally:
        save(dest / "trace.json", trace.snapshot())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--authorized-live", dest="mode", action="store_const", const="live")
    flags.add_argument("--smoke", dest="mode", action="store_const", const="smoke")
    # 仅影响本次 CLI，维持单轮请求总预算和独立的计费图片硬上限。
    live.LIMITS.update(chat=7, reference=8, image=1)
    with TemporaryDirectory(dir=ROOT) as directory:
        trial(ROOT / directory, parser.parse_args().mode or "check")
