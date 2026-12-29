"""P8 同图验证。默认全程模拟，仅 --authorized-live 使用真实连接，逐款互斥，不重试。"""

import argparse
import json
from dataclasses import replace
from unittest.mock import patch

import httpx
from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.editorial import edit_campaign
from app.application.harness import execution
from app.application.retrieval import feed
from app.application.tools.selling_copy import selling_copy
from app.domain.design.models import Brief, Kind, Profile
from app.domain.execution import Limits
from app.infrastructure.config import Settings
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vector.semantic_index import SemanticIndex

from .p6_live import CACHE, SAMPLES
from .p7_live import PINNED
from .suite import PROMPT, ROOT, RUNS, digest, read, save
from .trial import EXPANDED

DEST = RUNS / "p8-live"
# 本轮固定的取证记录。续跑只读本轮的受控特征，不重复传图、不覆盖首轮。
PROOFS = {
    "B010": "4e8193304d3c39ba25fcdeea7da00d7ca52b5cb1d1e771ab64070f1372dc422c",
    "B013": "6f6d3cd8a36125e7a2f0c67df5db675561da895e7e84aec6894176b278806e42",
    "B001": "ee2bdd378381532411ed2f0b815c0e113326e954bfd3978fb93cfedabede1a37",
}
REVIEW = RUNS / "p8-text"
VISION = ("https://open.bigmodel.cn/api/paas/v4/chat/completions", "glm-4.6v-flash")
TEXT = ("https://api.deepseek.com/chat/completions", "deepseek-flash")
STEPS = (("文案商品取证", VISION), ("卖点多角度创作", TEXT), ("文案独立评审", TEXT))


class SampleProvider(ModelProvider):
    def __init__(self, cfg, transport, proof=None):
        super().__init__(cfg, transport)
        self.proof = proof
        self.sent = int(proof is not None)
        self.lines = []
        self.ballot = []

    def observe_ads(self, subject, facts):
        if self.proof is None:
            return super().observe_ads(subject, facts)
        if facts["F1"] != self.proof["fact"] or self.proof["process"]["observation"] not in {
            "已确认",
            "未确认主卖点",
        }:
            raise ValueError("本品依据不一致")
        seen = self.proof["process"]["seen"]
        if not set(seen).issubset(facts.values()):
            raise ValueError("特征定义已变化")
        return {"seen": [k for k, v in facts.items() if v in seen], "conflict": []}

    def request(self, endpoint, key, payload, label):
        if self.sent >= len(STEPS) or STEPS[self.sent] != (label, (endpoint, payload.get("model"))):
            raise RuntimeError("实测通路或预算不符")
        content = payload["messages"][0]["content"]
        if self.sent and (
            not isinstance(content, str) or "data:image" in content or "base64" in content
        ):
            raise RuntimeError("文字通路拒绝图片")
        self.sent += 1
        return super().request(endpoint, key, payload, label)

    def write_angles(self, data):
        self.lines = super().write_angles(data)
        return self.lines

    def blind_review(self, data):
        self.ballot = data["候选"]
        return super().blind_review(data)


def mock(req):
    msg = json.loads(req.content)["messages"][0]["content"]
    if isinstance(msg, list):
        result = {"seen": ["F1"], "conflict": []}
    else:
        data = json.loads(msg.splitlines()[-1])
        if "候选" in data:
            result = {
                "scores": [
                    {"id": v["id"], "specific": 2, "reason": 2, "natural": 2, "safe": True}
                    for v in data["候选"]
                ]
            }
        else:
            result = {
                "drafts": [
                    {
                        "angle": "选择",
                        "headline": "唇色深浅怎么挑"
                        if data["必含短语"] == "试色"
                        else "出门少带什么",
                        "subtitle": "对照试色，再挑深浅"
                        if data["必含短语"] == "试色"
                        else data["必含短语"] + "，出门少找一件",
                    }
                ]
            }
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})


def validate(live, text_only=None):
    dest = REVIEW if text_only else DEST
    # 先校验所有图像与画像，避免跑完首款才发现批次不一致。
    items = []
    for ref, label in SAMPLES.items():
        image = CACHE / (ref + ".png")
        clues = CACHE / (ref + ".json")
        row = read(clues)
        profile = Profile.model_validate(row["profile"])
        profile._copy_cues = tuple(row["cues"])
        if (
            (digest(image), digest(clues)) != PINNED[ref]
            or row["sha"] != PINNED[ref][0]
            or profile.category != label
        ):
            raise ValueError("底图或画像不是 P7 同批样本")
        proof = None
        if text_only:
            if text_only != ref:
                continue
            path = DEST / (ref + ".json")
            if digest(path) != PROOFS[ref]:
                raise ValueError("首轮证据发生变化")
            proof = read(path)
            if proof["image_hash"] != row["sha"] or proof["clue_hash"] != digest(clues):
                raise ValueError("首轮底图或画像不匹配")
        items.append((ref, profile, image, proof))
    cfg = (
        ModelRegistry(Settings.load()).combine("deepseek", "image", "auto").settings
        if live
        else Settings(
            chat_url=TEXT[0], chat_model=TEXT[1], reference_url=VISION[0], reference_model=VISION[1]
        )
    )
    if (cfg.reference_url, cfg.reference_model) != VISION or (cfg.chat_url, cfg.chat_model) != TEXT:
        raise ValueError("测试模型与授权不一致")
    cfg = replace(
        cfg, copy_vision=True, copy_judge=True, copy_p8=True, limits=Limits(requests=3, images=0)
    )
    model = SemanticIndex(EXPANDED, ROOT / "runtime/models/clip-b32").online_model()
    if model is None:
        raise RuntimeError("缺少本地 P7 外观特征模型")
    if live:
        dest.mkdir(exist_ok=True)
    for ref, profile, image, proof in items:
        if live:
            if (dest / (ref + ".json")).exists():
                continue
            try:
                (dest / (ref + ".started")).touch(exist_ok=False)
            except FileExistsError:
                print(ref, "已占用，跳过")
                continue
        provider = SampleProvider(cfg, None if live else httpx.MockTransport(mock), proof)
        with execution(cfg) as run, Image.open(image) as photo:
            plan = DesignAgent(provider, False, appearance_encoder=lambda: model).compose(
                Brief(mode="model"), profile, None, subject=photo, request=PROMPT
            )
            edit_campaign(plan, PROMPT)
            selling_copy(plan, PROMPT, provider=provider, subject=photo)
            report = plan.marketing.selling
            copy = next(shot.text for shot in plan.shots if shot.kind == Kind.FEATURE)
            trace = run.audit()
            output = {
                "id": ref,
                "reused_observation": PROOFS[ref] if proof else None,
                "category": profile.category,
                "image_hash": digest(image),
                "clue_hash": PINNED[ref][1],
                "fact": report.primary,
                "process": report.process.model_dump() if report.process else None,
                "lines": provider.lines,
                "panel": report.reviewer,
                "ballot": provider.ballot,
                "edits": report.edits,
                "choice": report.choice,
                "copy": copy.model_dump() if copy else None,
                "candidates": [v.model_dump() for v in report.voices],
                "prompts": trace.prompts,
                "calls": [c.model_dump() for c in trace.calls],
            }
            if live:
                save(dest / (ref + ".json"), output)
            print(
                ref,
                report.primary,
                report.process,
                report.choice,
                report.reviewer,
                [(x.operation, x.http_status, x.business_code) for x in trace.calls],
                flush=True,
            )
            if not live and (
                len(trace.calls) != (2 if proof else 3) or report.reviewer != "独立模型评审完成"
            ):
                raise RuntimeError("离线检查未通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorized-live", action="store_true")
    parser.add_argument("--text-only", choices=PINNED)
    args = parser.parse_args()
    with patch.object(feed, "LIVE", feed.SEED):
        validate(args.authorized_live, args.text_only)
