"""Ad retrieval, independent review and real adapter contract with no live credentials."""

import base64
import io
import json
from collections import Counter

import httpx
import numpy as np
import pytest
from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.appearance import Observation, observe
from app.application.design.marketing import Intent, plan_copy
from app.application.evaluation.copy_review import review_copy
from app.application.harness import execution
from app.application.retrieval.ad_cases import library, load_cases, retrieve
from app.domain.design.models import Brief, Copy, Kind, Profile
from app.domain.execution import Limits
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from eval.blind import load_blind
from eval.suite import load_cases as suite

CLEAN = {
    "scene": "上班路上腾只手｜赶地铁，也能接电话",
    "feature": "双手留给咖啡｜背起随身物，拿上热饮",
    "detail": "沿着包边看｜侧边线条拐了个弯",
}


def profile(cat="背包"):
    return Profile(
        category=cat,
        name=cat,
        color="深调",
        method="test",
        source="本地识别",
        original_size=(812, 550),
    )


def test_source_separation_and_intent(tmp_path):
    rows = library()
    counts = Counter(c.category for c in rows)
    assert len(rows) >= 46 and len(counts) >= 21 and min(counts.values()) >= 2
    assert not {c.source for c in rows} & {c["key"] for c in load_blind() + suite()}
    aim = Intent("上班族", "担心单调", "个性", ())
    assert retrieve("手机壳", aim, "对镜自拍")[0].id == "AD040"
    assert "AD040" not in {c.id for c in retrieve("手机壳", aim, avoid="自拍")}
    assert not retrieve("新品类", aim)
    path = tmp_path / "ads.json"
    ad = rows[0].model_dump()
    for payload in ([ad, ad], [dict(ad, page="file:///etc/hosts")]):
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            load_cases(path)


def call(body, status=200, *, mode="model", enabled=True, limit=1, category="背包"):
    posted = []

    def answer(request):
        posted.append(json.loads(request.content))
        return httpx.Response(
            status,
            json={
                "choices": [{"message": {"content": json.dumps(body, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 536, "completion_tokens": 85, "total_tokens": 621},
            },
        )

    cfg = Settings(
        reference_url="https://vision.invalid/v1/chat/completions",
        reference_model="glm-4.6v-flash",
        reference_key="not-a-real-key",
        copy_vision=enabled,
        limits=Limits(requests=limit, images=0),
    )
    agent = DesignAgent(ModelProvider(cfg, httpx.MockTransport(answer)), False)
    with execution(cfg) as run:
        plan = agent.compose(
            Brief(mode=mode),
            profile(category),
            None,
            subject=Image.new("RGBA", (812, 550), "grey"),
            request="制作商品图，私人电话一二三，品牌名不能外传",
        )
        return posted, run.audit(), plan


def test_real_adapter_thumbnail_and_selected_writing():
    posted, audit, plan = call({"drafts": [CLEAN]})
    assert len(posted) == audit.requests == 1 and audit.confirmed_tokens == 621
    assert (
        not audit.images
        and audit.calls[0].operation == "copywriting"
        and "ad_copy" in audit.prompts
    )
    content = posted[0]["messages"][0]["content"]
    assert len(content) == 2
    text = content[0]["text"]
    assert all(word not in text for word in ("私人电话", "不能外传", "not-a-real-key"))
    cases = [c for c in library() if c.id in plan.marketing.cases]
    assert cases and all(
        c.move in text and c.excerpt not in text and c.page not in text and c.brand not in text
        for c in cases
    )
    data = base64.b64decode(content[1]["image_url"]["url"].split(",")[1])
    assert max(Image.open(io.BytesIO(data)).size) == 512
    assert plan.marketing.copy_model == "已返回"
    assert plan.marketing.selected == "多模态创作"
    assert plan.shots[0].text.headline == "上班路上腾只手"
    assert plan.shots[1].text is None
    assert "not-a-real-key" not in audit.model_dump_json()


@pytest.mark.parametrize(
    "response,code,state",
    [
        ({"drafts": [CLEAN]}, 429, "请求失败 HTTP 429"),
        ({"drafts": 123}, 200, "已响应，文案格式无效"),
        ({"drafts": [{}]}, 200, "无有效候选"),
        ({"drafts": [dict(CLEAN, feature="上山不怕雨｜防泼水下雨也能背")]}, 200, "候选未通过"),
    ],
)
def test_failure_or_veto_falls_back_once(response, code, state):
    posted, audit, plan = call(response, code)
    assert len(posted) == 1 and audit.images == 0
    assert plan.marketing.copy_model == state
    assert audit.calls[0].http_status == (code if code >= 400 else None)
    assert plan.marketing.selected != "多模态创作" and "防泼" not in plan.model_dump_json()


@pytest.mark.parametrize(
    "options", [{"enabled": False}, {"mode": "local"}, {"limit": 0}, {"category": "未确认"}]
)
def test_no_send(options):
    posted, audit, plan = call({"drafts": [CLEAN]}, **options)
    assert not posted and not audit.calls
    assert plan.marketing.copy_model in {"未调用", "预算不足"}


def test_locks_and_separate_review():
    pic = Image.new("RGBA", (280, 290), "orange")
    a = plan_copy(
        Brief(selling_points="可调节肩带"), profile(), None, pic, writer=lambda *_: [CLEAN]
    )
    lock = a.winner.copy[Kind.FEATURE]
    assert a.summary.evidence[Kind.FEATURE] == "用户卖点"
    assert all(g.copy[Kind.FEATURE] == lock for g in a.ranked)
    assert all(Kind.FEATURE not in g.written for g in a.ranked)
    better = a.winner.copy
    assert (
        review_copy(better, {}).score == review_copy(dict(reversed(list(better.items()))), {}).score
    )
    for word in ("承重", "折扣", "猫耳", "带扣", "立体声"):
        bad = better | {Kind.SCENE: Copy(headline=word, subtitle="出发吧")}
        assert review_copy(bad, {}).reason
    repeated = {k: Copy(headline="拍照先拿咖啡", subtitle="一起走") for k in better}
    assert review_copy(repeated, {}).score < review_copy(better, {}).score
    assert review_copy(repeated, {}, forbidden=("拍照",)).reason


def test_conflict_suppresses_model_and_cases():
    def fail(*_):
        pytest.fail("不能发送")

    a = plan_copy(
        Brief(),
        profile("键盘"),
        None,
        Image.new("RGB", (150, 150)),
        observation=Observation(conflict=True),
        writer=fail,
    )
    assert not a.summary.cases and "键" not in str(a.winner.copy)
    assert a.summary.basis == "用途待核对"


def test_no_visual_claim_on_low_margin():
    class Model:
        def images(self, imgs):
            return np.array([[1.0]])

        def texts(self, words):
            return np.array([[0.34], [0.33], [0.32]])

    assert observe(Model(), Image.new("RGB", (80, 80)), "游戏耳机") == Observation()
