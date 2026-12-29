"""End to end copy regression. External responses are fixtures, including the image model."""

import base64
import io
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.application.design.appearance import Observation
from app.application.design.marketing import plan_copy
from app.domain.design.art import ForegroundCheck
from app.domain.design.models import Brief, Copy, Profile
from app.infrastructure.config import ASSETS, Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app
from eval.marketing_report import online_results
from eval.suite import save


def test_ad_copy_follows_conversation_into_render(tmp_path):
    cfg = Settings(
        data=tmp_path,
        shopping=False,
        vector_search=False,
        copy_vision=True,
        reference_url="https://mock.invalid/chat/completions",
        reference_model="glm-4.6v-flash",
        reference_key="fixture-vision",
        image_url="https://mock.invalid/images/generations",
        image_model="paint",
        image_key="fixture-image",
    )
    sent = []

    def reply(req):
        body = json.loads(req.content)
        if body["model"] != "paint" and "你是电商文案作者" not in str(body["messages"]):
            # 同一连接上的背景及成品质检按正常的“无判据”路径回退到本地。
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        sent.append(body["model"])
        if body["model"] == "paint":
            pixels = io.BytesIO()
            Image.new("RGB", (512, 512), "wheat").save(pixels, "PNG")
            return httpx.Response(
                200, json={"data": [{"b64_json": base64.b64encode(pixels.getvalue()).decode()}]}
            )
        assert req.headers["authorization"] == "Bearer fixture-vision"
        assert "写法" in body["messages"][0]["content"][0]["text"]
        draft = {
            "scene": "下班，换首歌｜留几分钟给自己",
            "feature": "路上也能听专辑｜把回家的路留给歌单",
            "detail": "耳边有道弧｜沿着头梁看看轮廓",
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"drafts": [draft]})}}]}
        )

    provider = ModelProvider(cfg, httpx.MockTransport(reply))
    with TestClient(create_app(cfg, vision=LocalVision(None), provider=provider)) as api:
        response = api.post(
            "/api/chat",
            data={
                "message": "商品名是头戴式耳机，帮我制作一套商品展示图",
                "chat_model_id": "local",
                "image_model_id": "image",
                "search_mode": "auto",
            },
            files={
                "image": ("headphones.png", (ASSETS / "headphones.png").read_bytes(), "image/png")
            },
        )
        assert response.status_code == 200, (response.text, sent)
        turn = response.json()["turns"][-1]
        assert turn["job"]["state"] == "done"
        plan = turn["job"]["plan"]
        assert sent.count("glm-4.6v-flash") == 1 and sent.count("paint") == 1
        assert plan["marketing"]["cases"] and plan["marketing"]["copy_model"] == "已返回"
        assert "scene" in plan["marketing"]["written_roles"], plan["marketing"]
        assert plan["shots"][0]["text"]["headline"] == "下班，换首歌"
        assert "fixture-vision" not in response.text and "mock.invalid" not in response.text


@pytest.mark.parametrize(("cue", "expected"), [("长柄刷头", "长柄刷头"), ("浅粉瓶身", "")])
def test_alpha_repair_keeps_category_skips_color(cue, expected):
    key = "彩妆" if expected else "水瓶"
    profile = Profile(
        category=key,
        name=key,
        color="深调",
        method="test",
        source="本地识别",
        original_size=(200, 300),
        foreground=ForegroundCheck(before=0.64, after=1, restored=True),
    )
    choice = plan_copy(
        Brief(),
        profile,
        None,
        Image.new("RGBA", (200, 300), "grey"),
        observation=Observation(cue, Copy(headline="看到这里")),
    )
    assert choice.summary.cases and choice.summary.cue == expected
    if expected:
        assert "睫毛" not in str(choice.ranked)


def test_report_rejects_unpaired_live_receipts(tmp_path):
    save(tmp_path / "B002.json", {"id": "B002", "sha256": "wrong", "audit": {}, "strategy": {}})
    with pytest.raises(ValueError, match="不符"):
        online_results(tmp_path)
    with pytest.raises(ValueError, match="三条"):
        online_results(tmp_path / "empty")
