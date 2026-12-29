"""Explicit, one-shot paid calibration. Never imported by the offline runner."""

import argparse
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from app.application.retrieval.library import VisualLibrary
from app.application.tools.product_tools import ProductTools
from app.application.workflows.activity import RunTrace
from app.application.workflows.turn import ProductTurn
from app.composition import Studio
from app.domain.design.models import StudioError
from app.domain.execution import Limits
from app.infrastructure.config import ASSETS, MarketSettings, QueueConfig, Settings, TraceConfig
from app.infrastructure.embedding.visual_encoder import VisualEncoder
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.rendering.aesthetic import AD_DIGEST, read_head
from app.infrastructure.vector.semantic_index import SemanticIndex
from app.infrastructure.vision.local import decode
from scripts.evaluate_retrieval import Holdout, describe

from .engine import api_cost, score_outputs
from .suite import PROMPT, RUNS, RUNTIME, SNAP, digest, load_cases, products, save

LIMITS = {"chat": 3, "reference": 5, "image": 1}
MODELS = {
    "chat": ("deepseek-flash", "https://api.deepseek.com/chat/completions"),
    "reference": ("glm-4.6v-flash", "https://open.bigmodel.cn/api/paas/v4/chat/completions"),
    "image": ("glm-image", "https://open.bigmodel.cn/api/paas/v4/images/generations"),
}
DEST = RUNS / "p20-live"


class CalibrationProvider(ModelProvider):
    def __init__(self, settings, dest):
        super().__init__(settings)
        self.dest = dest
        self.counts = dict.fromkeys(LIMITS, 0)
        self.lock = Lock()
        for role, (model, url) in MODELS.items():
            if (
                getattr(settings, role + "_model") != model
                or getattr(settings, role + "_url") != url
                or not getattr(settings, role + "_key")
            ):
                raise StudioError(f"未配置指定的 {role} 服务")

    def request(self, endpoint, key, payload, label):
        role = next(
            (r for r, pair in MODELS.items() if pair == (payload.get("model"), endpoint)), None
        )
        with self.lock:
            if (
                self.dest is None
                or not role
                or self.counts[role] >= LIMITS[role]
                or key != getattr(self.cfg, role + "_key")
                or payload.get("n", 1) != 1
                or (
                    role == "image"
                    and set(payload) - {"model", "n", "prompt", "size", "watermark_enabled"}
                )
            ):
                raise StudioError("超出单样本校准授权范围")
            self.counts[role] += 1
            save(self.dest / "attempts.json", self.counts)
            print(role, self.counts[role], label, flush=True)
        return super().request(endpoint, key, payload, label)

    def generate_scene(self, *args, **kwargs):
        scene = super().generate_scene(*args, **kwargs)
        scene.save(self.dest / "plate.png")
        return scene


class Trial(Studio):
    def provider_for(self, settings):
        return self.provider


def run(temp, paid=False):
    case = load_cases()[55]
    query = SNAP / "queries" / case["id"]
    if (
        case["id"] != "P056"
        or digest(query) != "f1b3a677ebca36124c79e399e41306ca6269eb11e59611c70ebe1d6af96e9cf3"
        or digest(query) != case["sha256"]
    ):
        raise ValueError("音箱校准底图不匹配")
    settings = replace(
        Settings.load(),
        data=temp,
        queue=QueueConfig(),
        tracing=TraceConfig(),
        shopping=False,
        discovery=(),
        market_ingest=(),
        mysql_ingest=False,
        use_legacy=False,
        markets=MarketSettings(),
        edit_feature=False,
        edit_url="",
        edit_key="",
        edit_model="",
        limits=Limits(requests=sum(LIMITS.values()), images=1),
    )
    route = ModelRegistry(settings).combine("deepseek", "image", "local")
    provider = CalibrationProvider(route.settings, DEST if paid else None)
    index = SemanticIndex(SNAP, RUNTIME / "models/clip-b32")
    if not index.current():
        raise ValueError("请先核对冻结语义图库")
    model = index.online_model()
    head = read_head(ASSETS / "aesthetic/ad-v1.f32", AD_DIGEST)
    hold = Holdout(index, products(index))
    hold.begin(case["key"])
    studio = Trial(
        settings, provider=provider, library=VisualLibrary(hold, VisualEncoder(RUNTIME / "vision"))
    )
    studio.food_check.model = model
    image = decode(query.read_bytes())
    turn = ProductTurn(studio, RunTrace(None), [], PROMPT, image, None, route, True)
    if (
        turn.mode != "model"
        or turn.sources
        or turn.cfg.shopping
        or turn.search_mode != "local"
        or turn.read_only
    ):
        raise ValueError("实际模型或检索范围不正确")
    turn.folder = temp / "scratch"
    turn.folder.mkdir()
    tools = ProductTools(turn)
    if not paid:
        print("P056 · 只检查配置，未发送模型请求")
        return
    DEST.mkdir(exist_ok=False)  # exclusive even across restarts or concurrent invocations
    row = {
        "case": case,
        "ok": False,
        "started": datetime.now(UTC).isoformat(),
        "models": [m for m, _ in MODELS.values()],
        "steps": {},
    }
    start = perf_counter()
    try:
        for stage in [
            "inspect_product",
            "search_subjects",
            "search_designs",
            "analyze_references",
            "direction",
            "create_product_set",
        ]:
            before = perf_counter()
            print(stage, flush=True)
            if stage == "direction":
                args = {}
                with tools.harness.bind():
                    try:
                        direction = turn.direction()
                        row["direction"] = direction.action
                        if direction.action == "create":
                            args = direction.model_dump(
                                mode="json", exclude={"answer", "action"}, exclude_defaults=True
                            )
                    except StudioError:
                        row["direction"] = "fallback"
            else:
                result = tools.invoke(
                    stage,
                    args
                    if stage == "create_product_set"
                    else {"top_k": 5}
                    if stage.startswith("search_")
                    else {},
                )
                if stage == "inspect_product":
                    row["identified"] = result["品类"]
                if stage.startswith("search_"):
                    space = "subject" if stage == "search_subjects" else "design"
                    row[space] = [describe(h) for h in turn.hits if h.asset.space == space]
                    if not row[space] or space not in hold.logs:
                        raise ValueError("无可用的留出检索结果")
            row["steps"][stage] = round(perf_counter() - before, 4)
        job = studio.store.get(turn.job_id)
        if job["state"] != "done":
            raise ValueError("未交付")
        plan = job["plan"]
        row["elapsed"] = round(perf_counter() - start, 4)
        row["shots"] = score_outputs(
            model, head, image, plan, studio.store.workdir(turn.job_id), DEST
        )
        row["background"] = plan.background
        row["usage"] = plan.production.background if plan.production else None
        row["review"] = plan.review.status if plan.review else None
        row["art"] = plan.references.art.source if plan.references and plan.references.art else None
        row["checks"] = {k.value: v.model_dump(mode="json") for k, v in plan.scene_checks.items()}
        row["commercial"] = plan.commercial.model_dump(mode="json")
        row["ok"] = True
    except Exception as exc:
        row["error"] = type(exc).__name__
        raise
    finally:
        audit = tools.harness.audit()
        row.update(
            counts=provider.counts, audit=audit.model_dump(mode="json"), cost=api_cost(audit)
        )
        plate = DEST / "plate.png"
        if plate.exists():
            row["plate_sha256"] = digest(plate)
        save(DEST / "live.json", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-paid-p056", action="store_true")
    with TemporaryDirectory(prefix="mopian_p20_") as scratch:
        run(Path(scratch), parser.parse_args().confirm_paid_p056)
