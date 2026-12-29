"""三件样品的独立文案验证。prepare 禁止联网，live 需明确授权，限一次性执行。"""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.editorial import edit_campaign
from app.application.harness import execution
from app.application.tools.selling_copy import selling_copy
from app.domain.design.models import Brief, Kind, Profile
from app.domain.execution import Limits
from app.infrastructure.config import Settings
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider

from .blind import BlindHoldout, load_blind
from .suite import PROMPT, ROOT, RUNS, digest, read, save
from .trial import EXPANDED

SAMPLES = {"B010": "充电宝", "B013": "唇妆", "B001": "入耳式耳机"}
CACHE = ROOT / ".cache/p6-samples"
DEST = RUNS / "p6-live"


class Prepared(BaseException):
    pass


def prepare():
    from . import engine

    CACHE.mkdir(exist_ok=True)
    with (
        TemporaryDirectory() as scratch,
        patch.object(engine, "SNAP", EXPANDED),
        patch.object(engine, "Holdout", BlindHoldout),
    ):
        bench = engine.Benchmark(scratch, ["hybrid"])
        for case in load_blind():
            key = case["id"]
            if key not in SAMPLES:
                continue

            def capture(self, brief, profile, idea, *, subject, key=key, **kw):
                if profile.category != SAMPLES[key] or brief.selling_points:
                    raise ValueError("unexpected category or claims")
                subject.save(CACHE / (key + ".png"))
                save(
                    CACHE / (key + ".json"),
                    {
                        "profile": profile.model_dump(mode="json"),
                        "cues": profile._copy_cues,
                        "sha": digest(CACHE / (key + ".png")),
                    },
                )
                print(key, profile.category, profile._copy_cues, flush=True)
                raise Prepared

            with patch.object(DesignAgent, "compose", capture):
                try:
                    bench.run(case, "hybrid", Path(scratch) / key)
                except Prepared:
                    continue
                raise ValueError("未能准备底图 " + key)


class Limited(ModelProvider):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.sent = set()
        self.feature_lines = []

    def write_ads(self, subject, context):
        # 只存模型返回的卖点短句，用于区分原句、局部修订与本地撰写。
        rows = super().write_ads(subject, context)
        self.feature_lines = [row["feature"] for row in rows]
        return rows

    def request(self, endpoint, key, payload, label):
        expected = {
            "商品文案创作": (
                "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                "glm-4.6v-flash",
            ),
            "文案独立评审": ("https://api.deepseek.com/chat/completions", "deepseek-flash"),
        }
        if label in self.sent or expected.get(label) != (endpoint, payload["model"]):
            raise RuntimeError("超出实测授权")
        self.sent.add(label)
        return super().request(endpoint, key, payload, label)


def validate(live, *, dest=DEST, pinned=None, sample=None):
    import json

    import httpx

    if live:
        cfg = ModelRegistry(Settings.load()).combine("deepseek", "image", "auto").settings
        cfg = replace(cfg, copy_judge=True, copy_p8=False, limits=Limits(requests=2, images=0))
        if not Limited(cfg).can_judge_ads:
            raise RuntimeError("模型连接未就绪")
    else:
        cfg = Settings(
            copy_judge=True,
            copy_vision=True,
            reference_url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
            reference_model="glm-4.6v-flash",
            chat_url="https://api.deepseek.com/chat/completions",
            chat_model="deepseek-flash",
        )

    def answer(request):
        msg = json.loads(request.content)["messages"][0]["content"]
        result = (
            {"drafts": []}
            if isinstance(msg, list)
            else {
                "scores": [
                    {"id": v["id"], "specific": 2, "reason": 2, "natural": 2, "safe": True}
                    for v in json.loads(msg.strip().splitlines()[-1])["候选"]
                ]
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    from app.infrastructure.vector.semantic_index import SemanticIndex

    model = SemanticIndex(EXPANDED, ROOT / "runtime/models/clip-b32").online_model()
    assert model is not None
    validated = []
    for name, category in SAMPLES.items():
        row = read(CACHE / (name + ".json"))
        p = Profile.model_validate(row["profile"])
        p._copy_cues = tuple(row["cues"])
        image = CACHE / (name + ".png")
        if p.category != category or row["sha"] != digest(image):
            raise RuntimeError("商品样本不一致")
        if pinned and (digest(image), digest(CACHE / (name + ".json"))) != pinned[name]:
            raise RuntimeError("验证样本或线索已变化")
        validated.append((name, p, image))
    if sample:
        if sample not in SAMPLES or not pinned:
            raise ValueError("未核准的复测样本")
        validated = [v for v in validated if v[0] == sample]
    if live:
        dest.mkdir(exist_ok=bool(sample))
        if sample:
            if (dest / (sample + ".json")).exists():
                raise ValueError("已有实测记录")
            # 在首个请求前占用样本，进程中断后也不自动再发。
            (dest / (sample + ".started")).touch(exist_ok=False)
    for name, p, image in validated:
        provider = Limited(cfg)
        if not live:
            provider.transport = httpx.MockTransport(answer)
        with execution(cfg) as run, Image.open(image) as pic:
            plan = DesignAgent(provider, False, appearance_encoder=lambda: model).compose(
                Brief(mode="model"), p, None, subject=pic, request=PROMPT
            )
            edit_campaign(plan, PROMPT)
            failed = any(c.error for c in run.audit().calls if c.operation == "copywriting")
            selling_copy(plan, PROMPT, provider=None if sample and failed else provider)
            m = plan.marketing
            s = m.selling
            text = next(shot.text for shot in plan.shots if shot.kind == Kind.FEATURE)
            summary = {
                "id": name,
                "category": p.category,
                "fact": s.primary,
                "draft_status": m.copy_model,
                "checks": m.draft_checks,
                "lines": provider.feature_lines,
                "verified": [v.model_dump() for v in m.visual_drafts],
                "revisions": m.draft_edits,
                "rejected": s.rejected,
                "edits": s.edits,
                "image_hash": digest(image),
                "shortlisted": sum(v.voice.startswith("视觉创作") for v in s.voices),
                "eligible_visual": len(m.visual_drafts),
                "panel": s.reviewer,
                "choice": s.choice,
                "copy": text.model_dump() if text else None,
                "candidates": [v.model_dump() for v in s.voices],
                "calls": [c.model_dump() for c in run.audit().calls],
            }
            print(
                name,
                m.copy_model,
                len(m.visual_drafts),
                s.reviewer,
                s.choice,
                [
                    (c["operation"], c["http_status"], c["business_code"], c["retry_after_seconds"])
                    for c in summary["calls"]
                ],
                flush=True,
            )
            if live:
                save(dest / (name + ".json"), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "mock", "live"])
    arg = parser.parse_args()
    if arg.command == "prepare":
        prepare()
    else:
        validate(arg.command == "live")
