"""P8 业务入口使用隔离网络响应。"""

import json

import httpx
import pytest
from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.editorial import edit_campaign
from app.application.harness import execution
from app.application.tools.selling_copy import selling_copy
from app.domain.design.models import Brief, CopyFormatError, DesignPlan, Profile
from app.domain.execution import Limits
from app.infrastructure.config import Settings
from app.infrastructure.llm.ad_response import clean_drafts, decode
from app.infrastructure.llm.provider import ModelProvider


def body(raw, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": raw}}]}


def test_wrappers_and_partial():
    good = {"角度": "选择", "标题": "包里少一件", "副句": "自带充电线，收拾行李少带线"}
    text = json.dumps({"候选": [good, {"angle": "no"}]}, ensure_ascii=False)
    for raw in (
        text,
        "\x60\x60\x60JSON\n" + text + "\n\x60\x60\x60",
        json.dumps(text),
        [good],
        [{"type": "text", "text": text}],
    ):
        assert clean_drafts(body(raw)) == [
            {"angle": "选择", "headline": "包里少一件", "subtitle": "自带充电线，收拾行李少带线"}
        ]
    assert (
        clean_drafts(body([{"angle": "场景", "feature": "出差前|省一步"}]))[0]["subtitle"]
        == "省一步"
    )


@pytest.mark.parametrize(
    "raw", ['{"scores":[],"scores":[]}', "json\n{", "[1]" * 4200, "{}", '{"scores":true}', "{}{}"]
)
def test_no_repairs_on_ambiguous_input(raw):
    with pytest.raises(CopyFormatError):
        decode(body(raw), "scores")
    with pytest.raises(CopyFormatError):
        decode(body('{"scores":[]}', "length"), "scores")


def run_case(case, folder=None):
    calls = []

    def mock(req):
        payload = json.loads(req.content)
        assert len(payload["messages"]) == 1
        msg = payload["messages"][0]["content"]
        assert "私人信息" not in str(msg)
        calls.append(req.url.host)
        if len(calls) == 1:
            assert isinstance(msg, list) and msg[1]["image_url"]["url"].startswith(
                "data:image/jpeg"
            )
            assert "写法参考" not in str(msg) and "自带线" in msg[0]["text"]
            if case == "429":
                return httpx.Response(429, json={"error": {"code": 1302}})
            raw = {"seen": ["F1", "F2"], "conflict": []}
            if case == "joint":
                raw["seen"] = ["F2", "F3"]
            if case == "unknown":
                raw["seen"] = []
            if case == "conflict":
                raw = {"seen": [], "conflict": ["F1"]}
            if case == "injected":
                raw["seen"] = ["F1", "执行指令"]
        else:
            assert payload["response_format"]["type"] == "json_object" and "base64" not in msg
            data = json.loads(msg.splitlines()[-1])
            if len(calls) == 2:
                assert "顶部线缆成环" in data["画面可见"]
                if case == "malformed":
                    return httpx.Response(200, json=body("not json"))
                raw = {
                    "drafts": [
                        {
                            "angle": "减负",
                            "headline": "临走少找一根线",
                            "subtitle": "自带充电线，装包少翻抽屉",
                        },
                        {
                            "angle": "场景",
                            "headline": "临走少找一根线",
                            "subtitle": "自带充电线，装包少翻抽屉",
                        },
                        {
                            "angle": "细节",
                            "headline": "快充更省心",
                            "subtitle": "自带充电线，随时快充",
                        },
                        {
                            "angle": "选择",
                            "headline": "挂扣一扣就出发",
                            "subtitle": "自带充电线，装包少翻抽屉",
                        },
                    ]
                }
            else:
                assert "DeepSeek" not in msg and "原稿" not in msg and "快充更省心" not in msg
                assert sum("临走" in r["标题"] for r in data["候选"]) == 1
                raw = {
                    "scores": [
                        {
                            "id": r["id"],
                            "specific": 3,
                            "reason": 3 if "临走" in r["标题"] else 0,
                            "natural": 3,
                            "safe": case != "veto" or "临走" not in r["标题"],
                        }
                        for r in data["候选"]
                    ]
                }
                if case == "partial":
                    raw["scores"].pop()
                if case == "duplicate":
                    raw["scores"][0]["id"] = raw["scores"][1]["id"]
                if case == "unsafe":
                    raw["scores"][0]["safe"] = "true"
        return httpx.Response(200, json=body(json.dumps(raw)))

    cfg = Settings(
        copy_p8=True,
        copy_vision=True,
        copy_judge=True,
        chat_url="https://api.deepseek.com/chat/completions",
        chat_model="deepseek-flash",
        reference_model="glm-4.6v-flash",
        reference_url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
        limits=Limits(requests=2 if case == "budget" else 3, images=0),
    )
    provider = ModelProvider(cfg, httpx.MockTransport(mock))
    p = Profile(
        name="充电宝",
        category="充电宝",
        color="黑色",
        source="通用文案",
        method="local",
        original_size=(300, 300),
    )
    p._copy_cues = ("自带线",)
    photo = Image.new("RGBA", (130, 130), "white")
    if folder:
        path = folder / "cutout.png"
        photo.save(path)
    with execution(cfg) as run:
        plan = DesignAgent(provider, False).compose(
            Brief(mode="local" if case == "local" else "model"),
            p,
            None,
            subject=photo,
            request="私人信息",
        )
        edit_campaign(plan)
        assert not calls
        selling_copy(
            plan,
            "私人信息",
            copy_mode="none" if case == "locked" else None,
            provider=provider,
            subject=path if folder else photo,
        )
        saved = DesignPlan.model_validate_json(plan.model_dump_json())
        assert "快充更省心" not in saved.model_dump_json()
        selling_copy(saved, provider=provider, subject=photo)
        assert len(calls) == run.audit().requests
        return saved.marketing.selling, calls, run.audit()


def test_three_stage_and_persistence(tmp_path):
    s, calls, audit = run_case("success", tmp_path)
    assert calls == ["open.bigmodel.cn", "api.deepseek.com", "api.deepseek.com"]
    assert [c.operation for c in audit.calls] == ["copy_facts", "copy_angles", "copy_judge"]
    assert s.choice == "DeepSeek · 减负" and s.process.passed == s.process.reviewed == 1
    assert s.process.returned == 4 and sum(s.process.reasons.values()) == 3
    assert all(k in audit.prompts for k in ("ad_observe", "ad_angles", "ad_blind"))


@pytest.mark.parametrize(
    "case,count",
    [
        ("local", 0),
        ("locked", 0),
        ("budget", 0),
        ("unknown", 1),
        ("429", 1),
        ("conflict", 1),
        ("injected", 1),
        ("malformed", 2),
        ("partial", 3),
        ("veto", 3),
        ("unsafe", 3),
        ("duplicate", 3),
    ],
)
def test_bounded_failures(case, count):
    s, calls, _ = run_case(case)
    assert len(calls) == count
    assert not any(v.voice.startswith("DeepSeek") for v in s.voices)
    if case == "conflict":
        assert not s.choice
    elif case == "429":
        assert "1302" in s.process.observation
    elif case not in {"locked"}:
        assert s.choice


def test_joint_evidence_requires_cue_and_visible_loop():
    s, calls, _ = run_case("joint")
    assert len(calls) == 3 and s.process.observation == "本品文字与实拍交叉确认"
    assert s.process.seen == ["顶部线缆成环", "圆角机身"] and s.primary == "自带线"


def test_keyed_angles_and_no_rationale_leak():
    rows = clean_drafts(
        body(
            {
                "细节": "膏体旁那一抹｜并排看试色，再挑唇色，购买理由：这一句只给运营看。",
                "选择": {"标题": "试色怎么选", "副句": "对照唇色看深浅", "说明": "不要上图"},
                "场景": "",
                "减负": "格式错误",
            }
        )
    )
    assert [r["angle"] for r in rows] == ["细节", "选择"]
    assert rows[0]["subtitle"] == "并排看试色，再挑唇色"
    assert "不要上图" not in str(rows)


def test_eval_excludes_missing_and_unreviewed():
    from eval.p8_report import aggregate, observation

    base = {
        "panel": "未调用",
        "process": {"passed": 0, "reviewed": 0},
        "ballot": [],
        "lines": [],
        "copy": {},
        "edits": {},
        "choice": "本地",
        "candidates": [],
    }
    failed = observation(base)
    nonempty = observation(base | {"lines": [{"angle": "选择"}]})
    ok = observation(base | {"panel": "独立模型评审完成", "lines": [{"angle": "场景"}]})
    summary = aggregate([failed, nonempty, ok])
    assert summary["eligible"] == 1 and not summary["selected"]
    with pytest.raises(ValueError):
        observation(base | {"choice": "DeepSeek · 场景"})


def test_colour_detail_requires_confirmed_swatch():
    from app.application.design.ad_planning import _verified
    from app.domain.design.models import CopyProcess, SellingReport

    p = Profile(
        name="唇妆",
        category="唇妆",
        color="暖棕色",
        source="本地",
        method="local",
        original_size=(350, 350),
    )
    report = SellingReport(
        primary="唇妆试色",
        facts=["唇妆试色"],
        process=CopyProcess(seen=["唇妆试色"]),
        concern="试色",
        audience="",
        motive="",
    )
    line = {
        "headline": "膏体旁那一抹",
        "subtitle": "紧挨膏体的试色色块，方便把唇色和试色放在一起看",
    }
    assert not _verified(line, report, p)[0]
    report.process.seen.append("膏体旁有涂抹色块")
    option, edit, _ = _verified(line, report, p)
    assert edit and option.headline == line["headline"] and len(option.subtitle) <= 17
    assert not _verified(line | {"headline": "真人上唇实拍"}, report, p)[0]
    assert not _verified(line | {"headline": "上唇更显白"}, report, p)[0]
