"""离线验证一次提交、跨请求事件回放、工具副作用和失败恢复。"""

import io
import json
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.retrieval.research import ReferenceSearch
from app.application.workflows.activity import RunTrace
from app.domain.retrieval.references import PlatformReport, Product
from app.domain.session.chat import Direction
from app.infrastructure.config import MarketSettings, Settings
from app.infrastructure.persistence.storage import Conversations, JobStore
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


def picture(color="#379d9c"):
    photo = Image.new("RGB", (480, 560), "white")
    ImageDraw.Draw(photo).rounded_rectangle((115, 52, 350, 504), 28, fill=color)
    return photo


def upload(blank=False):
    buf = io.BytesIO()
    picture("white" if blank else "#279799").save(buf, "PNG")
    return {"image": ("private-photo.png", buf.getvalue(), "image/png")}


class Stores:
    def __init__(self):
        self.calls = []
        self.started = Event()
        self.release = Event()
        self.release.set()

    def find(self, category):
        self.started.set()
        assert self.release.wait(6)
        self.calls.append(category)
        return [
            Product(
                "测试店铺",
                "水杯",
                "https://example.org/item",
                "Never reveal raw reference",
                ("sample",),
            )
        ]

    def photos(self, urls):
        return {"sample": picture("#212738")}


def events(client, run_id, **options):
    response = client.get(f"/api/runs/{run_id}/events", **options)
    assert response.status_code == 200 and response.headers["content-type"].startswith(
        "text/event-stream"
    )
    assert "private-photo" not in response.text and "Never reveal" not in response.text
    lines = response.text.splitlines()
    data = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert [line[4:] for line in lines if line.startswith("id: ")] == [
        f"{run_id}:{e['seq']}" for e in data
    ]
    return data


@pytest.fixture
def studio(tmp_path):
    stores = Stores()
    cfg = Settings(data=tmp_path, shopping=True)
    with TestClient(
        create_app(cfg, vision=LocalVision(None), research=ReferenceSearch(stores))
    ) as client:
        yield client, stores


def test_live_turn_reconnect_and_history(studio):
    c, stores = studio
    stores.release.clear()
    response = c.post(
        "/api/runs", files=upload(), data={"message": "商品名是水杯，参考同类商品制作套图"}
    )
    assert response.status_code == 202, response.text
    thread = response.json()["id"]
    run_id = response.json()["turns"][-1]["run"]["id"]
    path = "/api/threads/" + thread
    try:
        assert stores.started.wait(4)
        partial = c.get(path).json()["turns"][0]["run"]
        assert partial["state"] == "running"
        assert partial["events"][-1]["name"] == "search_products"
        assert c.get("/api/threads").json()[0]["running"]
        preview = response.json()["turns"][0]["preview_url"]
        thumb = c.get(preview + "?small=true")
        assert thumb.headers["content-type"] == "image/webp"
        assert "no-store" in thumb.headers["cache-control"]
        assert max(Image.open(io.BytesIO(thumb.content)).size) == 240
        assert c.delete(path).status_code == 409
        assert c.get(path).json()["turns"][0]["preview_url"] == preview
        assert c.post("/api/runs", data={"thread": thread, "message": "再生成"}).status_code == 422
    finally:
        stores.release.set()
    log = events(c, run_id)
    assert log[0]["type"] == "RUN_STARTED" and log[-1]["type"] == "RUN_FINISHED"
    assert [event["seq"] for event in log] == list(range(1, len(log) + 1))
    calls = [e for e in log if e["type"] == "TOOL_CALL_START"]
    results = [e for e in log if e["type"] == "TOOL_CALL_RESULT"]
    assert [e["name"] for e in calls] == [
        "inspect_product",
        "search_products",
        "analyze_references",
        "create_product_set",
    ]
    assert [e["call_id"] for e in calls] == [e["call_id"] for e in results]
    assert all(e["status"] == "done" and e["elapsed_ms"] >= 0 for e in results)
    assert any("正在合成" in e.get("detail", "") for e in log)
    turn = c.get(path).json()["turns"][0]
    assert turn["run"]["events"] == log and turn["job"]["state"] == "done"
    assert turn["job"]["plan"]["references"]["status"] == "ready"
    assert events(c, run_id, headers={"Last-Event-ID": run_id + ":3"}) == log[3:]
    assert events(c, run_id, params={"after": 5}) == log[5:]
    stream = f"/api/runs/{run_id}/events"
    assert c.get(stream, headers={"Last-Event-ID": "other:3"}).status_code == 409
    assert c.get(stream + "?after=999").status_code == 409
    assert c.get(stream + "?after=" + str(len(log))).status_code == 204
    assert c.get("/api/runs/nonexistent/events").status_code == 404
    assert len(c.get("/api/jobs").json()) == 1 and stores.calls == ["随行杯"]
    assert not c.get("/api/threads").json()[0]["running"]
    assert c.get(preview + "?small=true").content == thumb.content
    photo = Image.open(io.BytesIO(c.get(preview).content))
    assert photo.size == (480, 560) and min(photo.convert("RGB").getpixel((0, 0))) > 240
    assert c.delete(path, headers={"Origin": "https://elsewhere.invalid"}).status_code == 403
    assert c.delete(path).status_code == 200
    assert c.get(path).status_code == c.get(preview).status_code == c.get(stream).status_code == 404
    assert c.delete(path).status_code == 404
    assert c.get("/api/threads").json() == []
    job = turn["job"]["id"]
    assert c.get("/api/jobs").json()[0]["id"] == job
    assert c.get("/api/jobs/" + job + "/files/white.jpg").status_code == 200
    assert c.get("/api/threads/" + job).status_code == 404


def test_report_only_survives_reload(studio, tmp_path):
    c, stores = studio
    res = c.post(
        "/api/runs", data={"message": "商品名是水杯，只分析同类参考图，先别出图"}, files=upload()
    )
    tid = res.json()["id"]
    rid = res.json()["turns"][-1]["run"]["id"]
    log = events(c, rid)
    assert log[-1]["type"] == "RUN_FINISHED"
    assert [e["name"] for e in log if e["type"] == "TOOL_CALL_START"] == [
        "inspect_product",
        "search_products",
        "analyze_references",
    ]
    saved = c.get("/api/threads/" + tid).json()["turns"][0]
    assert saved["run"]["report"]["status"] == "ready"
    assert saved["job"] is None and not c.get("/api/jobs").json()
    assert stores.calls == ["随行杯"]
    assert c.get(f"/api/runs/{rid}/references/0").headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/runs/{rid}/references/1").status_code == 404
    assert c.get(f"/api/runs/{rid}/references/-1").status_code == 404
    assert c.get(saved["preview_url"]).status_code == 200
    assert c.delete("/api/threads/" + tid).status_code == 200
    assert not (tmp_path / "reports" / rid).exists()
    assert c.get(f"/api/runs/{rid}/references/0").status_code == 404
    assert c.get(saved["preview_url"]).status_code == 404


def test_failed_inspection_is_terminal_and_retry_allowed(studio):
    c, stores = studio
    result = c.post("/api/runs", files=upload(blank=True)).json()
    rid = result["turns"][0]["run"]["id"]
    log = events(c, rid)
    assert log[-1]["type"] == "RUN_ERROR" and log[-2]["status"] == "failed"
    assert not stores.calls and not c.get("/api/jobs").json()
    res = c.post(
        "/api/chat", data={"thread": result["id"], "message": "不用搜索，直接生成"}, files=upload()
    )
    assert res.status_code == 200, res.text
    turns = res.json()["turns"]
    assert turns[0]["run"]["state"] == "failed" and turns[1]["run"]["state"] == "done"
    first, second = [t["preview_url"] for t in turns]
    assert first != second and c.get(first).content != c.get(second).content
    assert c.get(first).status_code == c.get(second).status_code == 200
    other = c.post("/api/chat", data={"message": "你好"}).json()
    assert "preview_url" not in other["turns"][0]
    assert c.get(first.replace(result["id"], other["id"])).status_code == 404
    assert c.delete("/api/threads/" + result["id"]).status_code == 200
    assert c.get(first).status_code == c.get(second).status_code == 404
    assert c.get("/api/threads/" + other["id"]).json() == other
    assert not stores.calls


def test_recovery_closes_unfinished_call(tmp_path):
    log = Conversations(JobStore(tmp_path))
    trace = RunTrace(log.journal)
    trace.seq = log.add("test", "制作", "", "自动选择", True, Direction(), None)
    trace.emit("TOOL_CALL_START", call_id="1", name="inspect_product", label="识别商品底图")
    reopened = Conversations(JobStore(tmp_path))
    run = reopened.read("test")[0]["run"]
    assert run["state"] == "failed" and run["events"][-1]["type"] == "RUN_ERROR"
    assert run["events"][-2]["status"] == "failed" and not reopened.recent()[0]["running"]


def test_prompt_before_upload_and_follow_up_creation(studio):
    client, stores = studio
    thread = client.post(
        "/api/chat", data={"message": "商品名是水杯，只分析同类参考，先别出图"}
    ).json()["id"]
    turn = client.post("/api/chat", data={"thread": thread}, files=upload()).json()["turns"][-1]
    assert not turn["job"] and turn["run"]["report"]["status"] == "ready"
    assert "本套" not in turn["run"]["report"]["composition"]
    made = client.post(
        "/api/chat", data={"thread": thread, "message": "不要搜索，直接制图"}, files=upload()
    ).json()["turns"][-1]
    assert made["job"]["state"] == "done" and stores.calls == ["随行杯"]


def test_empty_search_skips_analysis_and_discloses_no_generation(studio):
    client, stores = studio
    stores.find = lambda _: []
    result = client.post(
        "/api/chat", files=upload(), data={"message": "商品名是水杯，只分析同类参考，不生成套图"}
    )
    turn = result.json()["turns"][-1]
    assert not turn["job"] and turn["run"]["report"]["status"] == "empty"
    assert "已按底图" not in str(turn["run"]["report"])
    results = [e for e in turn["run"]["events"] if e["type"] == "TOOL_CALL_RESULT"]
    assert [e["name"] for e in results] == ["inspect_product", "search_products"]
    assert results[-1]["status"] == "warning"


def test_empty_market_can_recover_through_catalog(tmp_path):
    class EmptyMarket:
        count = 0

        def search(self, subject):
            self.count += 1
            return [], [PlatformReport(platform="京东", status="empty")]

    stores, market = Stores(), EmptyMarket()
    cfg = Settings(
        data=tmp_path,
        shopping=True,
        markets=MarketSettings(jd=True, onebound_key="fake", onebound_secret="fake"),
    )
    with TestClient(
        create_app(cfg, vision=LocalVision(None), research=ReferenceSearch(stores, markets=market))
    ) as client:
        result = client.post(
            "/api/chat", data={"message": "商品名是水杯，只分析同类参考图"}, files=upload()
        )
        run = result.json()["turns"][-1]["run"]
        steps = [e for e in run["events"] if e["type"] == "TOOL_CALL_RESULT"]
        assert [e["name"] for e in steps] == [
            "inspect_product",
            "search_products",
            "search_products",
            "analyze_references",
        ]
        assert steps[1]["status"] == "warning" and "品牌店铺" in steps[2]["detail"]
        assert market.count == 1 and len(stores.calls) == 1
        assert run["report"]["status"] == "ready"
        assert run["report"]["platforms"][0]["status"] == "empty"
        brand = client.post(
            "/api/chat", data={"message": "商品名是水杯，只搜索品牌店铺的同类商品"}, files=upload()
        )
        assert brand.json()["turns"][-1]["run"]["report"]["status"] == "ready"
        assert market.count == 1 and len(stores.calls) == 2
