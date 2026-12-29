"""Paired, retrieval-only regression on frozen P21 photographs. No network or generation."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.application.retrieval.library import VisualLibrary
from app.application.tools.product_tools import ProductTools
from app.application.workflows.activity import RunTrace
from app.application.workflows.turn import ProductTurn
from app.composition import Studio
from app.infrastructure.config import Settings
from app.infrastructure.embedding.visual_encoder import VisualEncoder
from app.infrastructure.vector.semantic_index import SemanticIndex
from app.infrastructure.vision.local import decode
from scripts.evaluate_retrieval import Holdout, describe

from .blind import BLIND, BlindHoldout, load_blind
from .contracts import verify_hits
from .engine import block_network
from .suite import FILES, PROMPT, RUNS, RUNTIME, SUITE, digest, load_cases, products, read, save
from .trial import EXPANDED

OUTPUT = RUNS / "multichannel"
WEIGHTS = RUNTIME / "models/clip-b32"


def run_one(studio, hold, case, fused):
    query = EXPANDED / "queries" / case["id"]
    if digest(query) != case["sha256"]:
        raise ValueError("底图已变更")
    hold.begin(case["key"])
    route = studio.registry.combine("local", "local", "local")
    turn = ProductTurn(
        studio, RunTrace(None), [], PROMPT, decode(query.read_bytes()), None, route, True
    )
    if turn.mode != "local" or turn.sources or turn.cfg.shopping:
        raise RuntimeError("仅允许离线检索")
    row = {"case": case, "arm": "hybrid", "ok": True, "steps": {}}
    with TemporaryDirectory() as work:
        turn.folder = Path(work)
        tools = ProductTools(turn)
        for stage in ("inspect_product", "search_subjects", "search_designs"):
            before = perf_counter()
            result = tools.invoke(stage, {} if stage == "inspect_product" else {"top_k": 5})
            row["steps"][stage] = round(perf_counter() - before, 5)
            if stage == "inspect_product":
                q = turn.semantic_query
                if not q or bool(getattr(q, "multi", None)) != fused:
                    raise RuntimeError(f"{case['id']} 发生模型回退")
                row["identified"] = result["品类"]
                row["basis"] = q.basis
                row["ocr_terms"] = len(q.multi["tokens"]) if fused else None
                continue
            space = "subject" if stage == "search_subjects" else "design"
            if space not in hold.logs:
                raise RuntimeError("未执行留出检索")
            hits = [describe(h) for h in turn.hits if h.asset.space == space]
            if any(("rrf+" in h["encoder"]) != fused for h in hits):
                raise RuntimeError("排序发生回退")
            row[space] = hits
        if tools.harness.audit().requests:
            raise RuntimeError("意外调用远程模型")
    row["filters"] = hold.logs
    return row


def identity():
    return {
        "gallery": {f: digest(EXPANDED / f) for f in FILES},
        "suites": [digest(SUITE), digest(BLIND)],
        "prompt": PROMPT,
    }


def run(arm, *, destination=None, local_socket=None):
    def offline(event, args):
        if local_socket and event == "socket.connect" and args[1] == local_socket:
            return
        block_network(event, args)

    sys.addaudithook(offline)
    fused = arm == "rrf"
    stamp = identity()
    for run_name in ("dev-p21", "blind-p21"):
        if read(RUNS / run_name / "manifest.json")["stamp"]["gallery"] != stamp["gallery"]:
            raise ValueError("图库快照与原始 P21 不一致")
    out = destination or OUTPUT / arm
    out.mkdir(exist_ok=True, parents=True)
    index = SemanticIndex(
        EXPANDED,
        WEIGHTS,
        **({"multichannel": True, "multi_cache": OUTPUT / "vectors.npz"} if fused else {}),
    )
    if not index.current():
        raise RuntimeError("无法加载冻结图库")
    with index.connect() as db:
        metadata = {
            i: (s, k, c)
            for i, s, k, c in db.execute(
                "SELECT id,space,product_id,category FROM media WHERE demo=0"
            )
        }
    for factory, cases in ((Holdout, load_cases()), (BlindHoldout, load_blind())):
        with TemporaryDirectory() as scratch:
            hold = factory(index, products(index))
            studio = Studio(
                Settings(data=Path(scratch), shopping=False),
                library=VisualLibrary(hold, VisualEncoder(RUNTIME / "vision")),
            )
            for n, case in enumerate(cases, 1):
                row = run_one(studio, hold, case, fused)
                verify_hits(row, hold, metadata)
                save(out / (case["id"] + ".json"), row)
                if n % 10 == 0 or n == 1 or n == len(cases):
                    print(arm, case["id"], "ok", flush=True)
    if identity() != stamp:
        raise RuntimeError("评估期间输入变化")
    save(
        out / "manifest.json",
        {
            "inputs": stamp,
            "rows": {
                c["id"]: digest(out / (c["id"] + ".json")) for c in load_cases() + load_blind()
            },
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=["clip", "rrf"])
    run(cli.parse_args().arm)
