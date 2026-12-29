"""P7 的局部改写、稿件来源和模型否决。测试只用内存中的模拟响应。"""

import json

import httpx
import pytest
from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.copy_revision import decisions, review_feature
from app.application.design.editorial import edit_campaign
from app.application.design.marketing import grounded_feature
from app.application.evaluation.selling_review import judge
from app.application.tools.selling_copy import selling_copy
from app.domain.design.models import Brief, DesignPlan, Profile
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider


def profile():
    p = Profile(
        name="充电宝",
        category="充电宝",
        source="通用文案",
        method="local",
        color="黑色",
        original_size=(400, 400),
    )
    p._copy_cues = ("自带线",)
    return p


def assess(raw):
    return review_feature(raw, "自带线", ["自带线"], profile(), "打包", grounded_feature)


@pytest.mark.parametrize(
    "part",
    [
        "整天续航",
        "轻松防水",
        "带有支架",
        "无需充电线",
        "支持快充",
        "买家一致好评",
        "支持USB-C",
        "配备蓝牙",
        "旗舰降噪",
        "没有自带线",
        "用了真皮",
        "全网最低",
        "暗藏卡槽",
        "是金属材质",
        "加微联系",
        "亲测有效",
    ],
)
def test_rewrite_cannot_launder_claims(part):
    pair, edit, why = assess("出差不用再翻包｜" + part)
    assert why and not edit and not pair


def test_retain_real_half_or_drop():
    pair, edit, why = assess("出门要带几件？｜临走省点心")
    assert not why and edit and pair.headline == "出门要带几件？" and "自带充电线" in pair.subtitle
    assert not assess("随心好时光｜心情很美好")[0]
    assert not assess("出差东西多｜")[0]
    assert assess("出差，少带一根线｜自带充电线，装进行李")[1:] == ("", "")
    for fact, d in decisions().items():
        assert all(d.fit(d.alternate)), fact
        assert not judge(d.alternate, fact=fact, facts=[fact], purpose="").reason, fact


@pytest.mark.parametrize("verdict", ["accept", "veto", "failure", "partial"])
def test_rewrite_in_real_flow(verdict):
    seen = []

    def serve(request):
        msg = json.loads(request.content)["messages"][0]["content"]
        seen.append(msg)
        if isinstance(msg, list):
            assert "核实词组" in msg[0]["text"] and "私人" not in msg[0]["text"]
            data = {
                "drafts": [
                    {"feature": "出门要带几件？｜临走省点心"},
                    {"feature": "出门快充｜支架可折叠"},
                    {"feature": "出门要带几件？｜临走省点心"},
                ]
            }
        else:
            assert (
                "快充" not in msg
                and "视觉创作" not in msg
                and "原稿" not in msg
                and "私人" not in msg
            )
            options = json.loads(msg.splitlines()[-1])["候选"]
            assert sum(o["标题"] == "出门要带几件？" for o in options) == 1
            if verdict == "failure":
                return httpx.Response(429)
            data = {
                "scores": [
                    {
                        "id": o["id"],
                        "safe": (o["标题"] == "出门要带几件？") == (verdict == "accept"),
                        "specific": 3,
                        "reason": 3,
                        "natural": 3,
                    }
                    for o in options
                ]
            }
            if verdict == "partial":
                data["scores"].pop()
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})

    cfg = Settings(
        copy_vision=True,
        copy_judge=True,
        reference_model="v",
        reference_url="https://test.example/vision",
        chat_model="j",
        chat_url="https://test.example/judge",
    )
    provider = ModelProvider(cfg, httpx.MockTransport(serve))
    plan = DesignAgent(provider, False).compose(
        Brief(mode="model"),
        profile(),
        None,
        subject=Image.new("RGBA", (120, 160), "white"),
        request="私人",
    )
    edit_campaign(plan)
    selling_copy(plan, provider=provider)
    m = plan.marketing
    s = m.selling
    assert m.draft_checks["修订通过"] == 1 and m.draft_checks["重复稿"] == 1
    assert "快充" not in plan.model_dump_json()
    assert len(seen) == 2 and s.choice
    if verdict == "accept":
        assert s.choice.startswith("视觉创作") and s.choice in s.edits
        assert plan.shots[2].text.headline == "出门要带几件？"
    else:
        assert not any(v.voice.startswith("视觉创作") for v in s.voices)
        assert plan.shots[2].text.headline != "出门要带几件？"
    saved = DesignPlan.model_validate_json(plan.model_dump_json())
    assert selling_copy(saved, provider=provider) == s.note and len(seen) == 2


@pytest.mark.parametrize("case", ["plain", "preference", "connector", "uncertain"])
def test_export_trials_use_real_jpg_and_protect_constraints(tmp_path, case):
    from copy import deepcopy
    from types import SimpleNamespace

    from app.application.evaluation.selling_review import trial_layout
    from app.domain.design.art import Candidate
    from app.domain.design.models import Copy, Kind, SellingReport, VoiceDraft

    k = Kind.FEATURE
    voices = [
        VoiceDraft(voice=f"稿{i}", text=Copy(headline=f"稿件{i}"), scores={"评分": 10})
        for i in range(5)
    ]
    report = SellingReport(
        audience="", concern="", motive="", choice="稿0", voices=voices, edits={"稿1": "定向改写"}
    )
    if case == "connector":
        report.voices[0].scores["具体接口"] = 1
    if case == "preference":
        report.voices[0].scores["同类文案偏好"] = 1
    candidate = Candidate.model_construct(
        ad_score=3.2,
        score=85,
        metrics={"reading": 0.82, "quiet": 0.8, "distribution": 0.72, "caption_px": 45},
    )
    check = SimpleNamespace(
        source_match=True, long_edge=0.9, crop=False, contrast=8, take_ids=[1], particles=0
    )
    shot = SimpleNamespace(kind=k, text=voices[0].text)
    plan = SimpleNamespace(
        marketing=SimpleNamespace(selling=report),
        shots=[shot],
        production=SimpleNamespace(candidates={k: [candidate]}, unified=False),
        creative=SimpleNamespace(options={k: [candidate]}),
        checks={k: check},
    )
    plan.model_copy = lambda deep: deepcopy(plan)

    def export(folder, value):
        for suffix in ("", "-small"):
            Image.new("RGB", (20, 20), (value,) * 3).save(folder / ("feature" + suffix + ".jpg"))

    export(tmp_path, 30)
    tried = []

    def draw(folder, trial, other, *, destination):
        tried.append(other.text.headline)
        trial.production.candidates[k] = trial.creative.options[k] = [candidate]
        export(destination, [34, 42, 49][len(tried) - 1])
        if len(tried) == 3:
            trial.checks[k].source_match = False

    def score(pic):
        return (None, None if case == "uncertain" else pic.getpixel((0, 0))[0] / 10)

    renderer = SimpleNamespace(render=draw, judge=SimpleNamespace(predict_pair=score))
    for _ in range(2):
        trial_layout(renderer, tmp_path, plan, shot)
    assert report.choice == ("稿2" if case == "plain" else "稿0")
    assert len(tried) == (3 if case == "plain" else 0)
    with Image.open(tmp_path / "feature.jpg") as src:
        assert src.getpixel((0, 0))[0] == (42 if case == "plain" else 30)
