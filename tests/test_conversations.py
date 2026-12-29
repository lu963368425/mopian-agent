import io
import json
import time
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    settings = Settings(data=tmp_path_factory.mktemp("conversations"))
    with TestClient(create_app(settings, vision=LocalVision(None))) as api:
        yield api


def send(c, prompt="", thread="", photo=False, **options):
    data = {"message": prompt, "thread": thread, **options}
    files = {}
    if photo:
        picture = Image.new("RGBA", (700, 900))
        ImageDraw.Draw(picture).rounded_rectangle((90, 30, 620, 870), radius=70, fill="#3d90ac")
        buf = io.BytesIO()
        picture.save(buf, "PNG")
        files["image"] = ("bottle.png", buf.getvalue(), "image/png")
    response = c.post("/api/chat", data=data, files=files)
    assert response.status_code == 200, response.text
    result = response.json()
    for _ in range(200):
        job = result["turns"][-1]["job"]
        if not job or job["state"] == "done":
            return result
        assert job["state"] != "failed", job
        time.sleep(0.06)
        result = c.get("/api/threads/" + result["id"]).json()
    pytest.fail("超时")


def test_prompt_before_image_and_versions(client):
    # 自动稿缺乏实物证据时可以留空。先给出真实卖点，确保后续确实有文字可删。
    topic = send(client, "商品名是随行杯，卖点是蓝色杯身，做一套暖色调的商品图")
    thread = topic["id"]
    assert "底图" in topic["turns"][0]["answer"]
    result = send(client, thread=thread, photo=True)
    job = result["turns"][-1]["job"]
    assert job["plan"]["profile"]["name"] == "随行杯"
    assert job["plan"]["brief"]["style"] == "warm"
    changed = send(client, "把海报标题改成「自在日常」", thread)
    newest = changed["turns"][-1]["job"]
    assert newest["id"] != job["id"]
    assert newest["plan"]["shots"][0]["text"]["headline"] == "自在日常"
    assert changed["turns"][1]["job"]["plan"] == job["plan"]

    def fetch(r, name):
        return client.get("/api/jobs/" + r["id"] + "/files/" + name).content

    assert fetch(job, "scene.jpg") != fetch(newest, "scene.jpg")
    for name in ["cutout.png", "feature.jpg", "detail.jpg", "white.jpg"]:
        assert fetch(job, name) == fetch(newest, name)
    cooler = send(client, "换成清透冷调", thread)["turns"][-1]["job"]
    assert cooler["plan"]["brief"]["style"] == "cool"
    assert cooler["plan"]["shots"][0]["text"]["headline"] == "自在日常"
    assert fetch(cooler, "cutout.png") == fetch(job, "cutout.png")
    assert cooler["plan"]["shots"][2]["text"]["headline"] == "蓝色杯身"
    final = send(client, "第三张去掉文字", thread)["turns"][-1]["job"]
    assert final["plan"]["shots"][2]["text"] is None
    assert final["plan"]["shots"][0] == cooler["plan"]["shots"][0]
    assert fetch(final, "feature.jpg") != fetch(cooler, "feature.jpg")
    assert (
        zipfile.ZipFile(
            io.BytesIO(client.get("/api/jobs/" + final["id"] + "/download").content)
        ).testzip()
        is None
    )
    assert len(next(t for t in client.get("/api/threads").json() if t["id"] == thread)["jobs"]) == 4


def test_invalid_message_and_unconfigured(client):
    assert client.post("/api/chat", data={"message": " "}).status_code == 422
    assert client.post("/api/chat", data={"message": "hello", "chat": "true"}).status_code == 422
    assert (
        client.post("/api/chat", data={"thread": "a" * 32, "message": "hello"}).status_code == 404
    )
    assert client.post("/api/chat", data={"message": "a" * 2001}).status_code == 422


def test_isolated(client):
    a = send(client, "自然光影")
    b = send(client, "帮我想几个海报标题")
    assert b["id"] != a["id"] and len(b["turns"]) == 1
    assert not b["turns"][0]["job"]
    assert "标题" in b["turns"][0]["answer"]


def test_followup_select_copy_and_reference_version(client):
    topic = send(
        client,
        "商品名是马克杯，卖点是圆润杯身、弧形手柄、柔和配色，做一套自然光影商品图",
        photo=True,
    )
    thread = topic["id"]
    job = topic["turns"][0]["job"]
    assert job["plan"]["shots"][2]["text"] == {
        "headline": "圆润杯身",
        "subtitle": "弧形手柄 · 柔和配色",
    }
    view = send(client, "查看白底图", thread)["turns"][-1]
    assert view["job"] is None
    assert view["reference"] == {"id": job["id"], "kind": "white"}
    send(client, "帮我想几个海报标题", thread)
    choice = send(client, "用第二个", thread)["turns"][-1]["job"]
    assert choice["plan"]["shots"][0]["text"]["headline"] == "忙里偷一口"
    changed = send(client, "商品名称改为青色水杯", thread)["turns"][-1]["job"]
    assert changed["plan"]["profile"]["name"] == "青色水杯"
    assert changed["plan"]["shots"] == choice["plan"]["shots"]
    assert "青色水杯" not in str(changed["plan"]["shots"])
    version = send(client, "再来一版", thread)["turns"][-1]["job"]
    assert version["plan"]["brief"]["style"] == "warm"
    assert version["plan"]["shots"] == changed["plan"]["shots"]
    assert client.get("/api/threads/" + thread).json()["turns"][1]["reference"] == view["reference"]


def test_external_chat_only_on_request(tmp_path):
    requests = []

    def reply(req):
        requests.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"action": "answer", "answer": "可以试试米色背景。"}
                            )
                        }
                    }
                ]
            },
        )

    cfg = Settings(
        data=tmp_path,
        chat_url="https://example.invalid/chat",
        chat_model="chat-test",
        chat_key="never-return",
    )
    provider = ModelProvider(cfg, transport=httpx.MockTransport(reply))
    with TestClient(create_app(cfg, vision=LocalVision(None), provider=provider)) as c:
        topic = send(c, "你好", model_id="local")
        assert not requests
        response = send(c, "适合什么背景？", topic["id"], model_id="chat")
        assert response["turns"][-1]["answer"] == "可以试试米色背景。"
        assert len(requests) == 1 and requests[0]["messages"][1]["content"] == "你好"
        assert "never-return" not in str(response) + c.get("/api/config").text


def test_legacy_jobs_stay_in_library_after_deleting_chat(tmp_path):
    from app.infrastructure.persistence.storage import Conversations, JobStore

    cfg = Settings(data=tmp_path, vector_search=False)
    with TestClient(create_app(cfg, vision=LocalVision(None))) as c:
        item = send(c, "商品名是水杯，直接制图", photo=True)
        turn = item["turns"][0]
        preview = turn["preview_url"]
        assert Image.open(io.BytesIO(c.get(preview).content)).mode == "RGBA"
    # 模拟工作台独立作品和未保留预览的旧消息。
    store = JobStore(tmp_path)
    legacy = "a" * 32
    store.create(legacy)
    store.update(legacy, "done", 100, "完成", store.get("demo")["plan"])
    log = Conversations(store)
    assert log.read(legacy)[0]["seq"] == 0
    assert log.preview(item["id"], turn["seq"], False)
    with TestClient(create_app(cfg, vision=LocalVision(None))) as c:
        assert c.get(preview).status_code == 200
        other = send(c, "查看白底图", thread=legacy)
        assert len(other["turns"]) == 2
        assert c.delete("/api/threads/" + legacy).status_code == 200
        assert c.get("/api/threads/" + legacy).status_code == 404
        assert c.get("/api/threads").json()[0]["id"] == item["id"]
        assert c.get(preview).status_code == 200
        assert c.get("/api/jobs/" + legacy).status_code == 200
        assert c.delete("/api/threads/" + item["id"]).status_code == 200
    reopened = Conversations(JobStore(tmp_path))
    assert reopened.recent() == []
    assert not reopened.read(legacy) and not reopened.read(item["id"])
    assert not reopened.preview(item["id"], turn["seq"], False)
    assert {j["id"] for j in reopened.store.recent()} == {legacy, turn["job"]["id"]}
