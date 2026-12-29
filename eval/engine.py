"""Offline adapter for the production tools. No chat loop, service database or live catalog."""

import asyncio
import shutil
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from PIL import Image

from app.application.product.product_source import digest as pixel_hash
from app.application.product.product_source import verify_cutout
from app.application.retrieval.library import VisualLibrary
from app.application.tools.product_tools import ProductTools
from app.application.workflows.activity import RunTrace
from app.application.workflows.turn import ProductTurn
from app.composition import Studio
from app.domain.design.models import Kind
from app.infrastructure.config import ASSETS, Settings
from app.infrastructure.embedding.visual_encoder import VisualEncoder
from app.infrastructure.rendering.aesthetic import AD_DIGEST, read_head
from app.infrastructure.vector.semantic_index import SemanticIndex
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.local import decode
from scripts.evaluate_retrieval import Holdout, describe

from .suite import PROMPT, RUNTIME, SNAP, digest, products, save


def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise PermissionError("离线评估不允许联网")


def api_cost(audit):
    if not audit.requests:
        return "0"
    return None if audit.unpriced else audit.cost_cny


def score_outputs(model, head, image, plan, folder, dest):
    with Image.open(folder / "cutout.png") as cut:
        verify_cutout(plan, cut.convert("RGBA"))
    if not plan.source or plan.source.upload_sha256 != pixel_hash(image):
        raise ValueError("商品来源校验失败")
    shots = {}
    for kind in Kind:
        path = dest / f"{kind}.jpg"
        shutil.copyfile(folder / path.name, path)
        with Image.open(path) as src:
            if src.size != (1600, 1600):
                raise ValueError("成图分辨率错误")
            shots[kind] = src.convert("RGB")
    vectors = model.images([image, *shots.values()])
    output = {}
    for kind, vector in zip(shots, vectors[1:], strict=True):
        ad = float(vector @ head[:-1] + head[-1])
        output[kind.value] = {
            "cosine": round(float(vectors[0] @ vector), 6),
            "ad": None if kind == Kind.WHITE else round(min(5, max(1, ad)), 4),
            "sha256": digest(dest / f"{kind}.jpg"),
        }
    return output


class Benchmark:
    def __init__(self, scratch, arms):
        sys.addaudithook(block_network)
        self.arms = {}
        semantic = SemanticIndex(SNAP, RUNTIME / "models/clip-b32")
        self.clip = semantic.online_model()
        if "hybrid" in arms and not semantic.current():
            raise RuntimeError("语义图库缺失")
        self.head = read_head(ASSETS / "aesthetic/ad-v1.f32", AD_DIGEST)
        for arm in arms:
            hybrid = arm == "hybrid"
            index = semantic if hybrid else SQLiteVectorIndex(SNAP)
            hold = Holdout(index, products(index))
            settings = Settings(data=Path(scratch) / arm, shopping=False, semantic_search=hybrid)
            studio = Studio(
                settings, library=VisualLibrary(hold, VisualEncoder(RUNTIME / "vision"))
            )
            studio.food_check.model = self.clip
            route = studio.registry.combine("local", "local", "local")
            self.arms[arm] = (studio, hold, route)

    def run(self, case, arm, dest, *, supervisor=False):
        studio, hold, route = self.arms[arm]
        dest.mkdir(exist_ok=True, parents=True)
        query = SNAP / "queries" / case["id"]
        if digest(query) != case["sha256"]:
            raise ValueError("输入发生变化")
        hold.begin(case["key"])
        stage = "decode"
        trace = RunTrace(None)
        tools = None
        row = {
            "case": case,
            "arm": arm,
            "ok": False,
            "subject": [],
            "design": [],
            "calls": 0,
            "cost": "0",
            "steps": {},
            "warnings": [],
        }
        with TemporaryDirectory() as work:
            start = perf_counter()
            try:
                image = decode(query.read_bytes())
                turn = ProductTurn(studio, trace, [], PROMPT, image, None, route, True)
                if turn.mode != "local" or turn.read_only or turn.sources or turn.cfg.shopping:
                    raise RuntimeError("评估配置错误")
                turn.folder = Path(work)
                tools = ProductTools(turn)
                invoke = tools.invoke

                def observe(name, args):
                    nonlocal stage
                    stage = name
                    # Match the P11 retrieval depth without hardcoding the new agent's order.
                    if name in ("search_subjects", "search_designs"):
                        args = {**args, "top_k": 5}
                    before = perf_counter()
                    result = invoke(stage, args)
                    row["steps"][stage] = round(perf_counter() - before, 4)
                    if trace.events[-1].get("status") == "warning":
                        row["warnings"].append(stage)
                    if stage == "inspect_product":
                        row["identified"] = result["品类"]
                        if arm == "hybrid" and not turn.semantic_query:
                            raise RuntimeError("未启用混合检索")
                    if stage.startswith("search_"):
                        space = "subject" if stage == "search_subjects" else "design"
                        if space not in hold.logs:
                            raise RuntimeError("未执行留出检索")
                        hits = [h for h in turn.hits if h.asset.space == space]
                        if arm == "hybrid" and any(h.clip_cosine is None for h in hits):
                            raise RuntimeError("语义检索发生回退")
                        row[space] = [describe(h) for h in hits]
                    return result

                if supervisor:
                    from app.application.agents import main_agent

                    with (
                        tools.harness.bind(),
                        patch.object(main_agent, "ProductTools", return_value=tools),
                        patch.object(tools, "invoke", observe),
                    ):
                        asyncio.run(main_agent.run_agent(turn))
                    if not trace.execution or trace.execution != tools.harness.audit():
                        raise RuntimeError("执行回执不匹配")
                    row["execution"] = trace.execution.model_dump(mode="json")
                else:
                    for name in (
                        "inspect_product",
                        "search_subjects",
                        "search_designs",
                        "analyze_references",
                        "create_product_set",
                    ):
                        if name != "analyze_references" or turn.hits:
                            observe(name, {})
                row["elapsed"] = round(perf_counter() - start, 4)
                stage = "evaluate"
                job = studio.store.get(turn.job_id)
                if job["state"] != "done":
                    raise ValueError("没有交付套图")
                plan = job["plan"]
                row["review"] = plan.review.status if plan.review else None
                row["shots"] = score_outputs(
                    self.clip, self.head, image, plan, studio.store.workdir(turn.job_id), dest
                )
                row["ok"] = True
            except Exception as exc:  # noqa: BLE001 - 单条失败也保留在分母及报告中
                traceback.print_exc()
                row["error"] = f"{stage} / {type(exc).__name__}"
                row.setdefault("elapsed", round(perf_counter() - start, 4))
            if tools:
                audit = tools.harness.audit()
                row.update(
                    calls=audit.requests,
                    cost=api_cost(audit),
                    unpriced=audit.unpriced,
                    tokens=audit.confirmed_tokens,
                )
            row["filters"] = hold.logs
            save(dest / "result.json", row)
            return row
