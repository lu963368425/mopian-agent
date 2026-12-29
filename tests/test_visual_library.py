"""隔离的图库、真实工具循环与本地合成。网络适配器只使用进程内替身。"""

import io
import json
import sqlite3
from dataclasses import replace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.retrieval.library import VisualLibrary
from app.application.retrieval.research import ReferenceSearch
from app.domain.design.models import StudioError, Style
from app.domain.retrieval.references import PlatformReport, Product
from app.domain.retrieval.visual import Asset
from app.infrastructure.config import MarketSettings, Settings
from app.infrastructure.embedding.visual_encoder import DESIGN, SUBJECT, VISION, VisualEncoder
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app
from scripts.vector_library import Record, import_records


def frame(bg="white", position=114, color="#238780"):
    image = Image.new("RGBA", (400, 400), bg)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((position, 54, position + 165, 346), 25, fill=color)
    return image


def attachment():
    out = io.BytesIO()
    frame().save(out, "PNG")
    return {"image": ("private.png", out.getvalue(), "image/png")}


def tools(run):
    return [e["name"] for e in run["events"] if e["type"] == "TOOL_CALL_START"]


SUB = Asset("subject", "a", "p", "随行杯", "素材标题不要发给模型")
ART = Asset("design", "a", "p", "随行杯", "日常通勤海报")


@pytest.fixture
def library(tmp_path):
    lib = VisualLibrary(SQLiteVectorIndex(tmp_path), VisualEncoder())
    assert lib.index.counts() == {"subject": 0, "design": 0}
    assert not lib.index.path.exists()
    lib.add(SUB, frame(), LocalVision(None))
    lib.add(ART, frame("#ffd19e", 185), LocalVision(None))
    return lib


def test_cosine_version_isolation_reimport_and_delete(library, tmp_path):
    db = SQLiteVectorIndex(tmp_path)
    assert db.counts() == {"subject": 1, "design": 1}
    subject = frame().crop((114, 54, 280, 347))
    vec = library.encoder.embed("subject", subject)
    assert set(vec) == {SUBJECT}
    db.upsert(SUB, vec, b"v1")
    db.upsert(SUB, vec, b"v2")
    db.upsert(replace(SUB, asset_id="b"), vec, b"another view")
    hits = db.search("subject", vec, "随行杯", 5, 0.9)
    assert len(hits) == 1 and hits[0].score == pytest.approx(1) and hits[0].jpeg == b"v2"
    assert not db.search("subject", vec, "背包", 1, 0)
    assert not db.search("design", vec, "", 1, 0)
    assert not db.search("subject", vec, "", 2, 1.01)
    with pytest.raises(StudioError):
        db.upsert(SUB, {SUBJECT: np.zeros_like(vec[SUBJECT])}, b"invalid")
    with pytest.raises(StudioError):
        db.upsert(SUB, {DESIGN: vec[SUBJECT]}, b"invalid")
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE embeddings SET encoder='old' WHERE space='subject' AND id='a'")
        conn.execute("UPDATE embeddings SET vector=x'12' WHERE space='subject' AND id='b'")
    assert not db.search("subject", vec, "", 2, -1)
    db.remove("subject", "a")
    assert db.counts() == {"subject": 1, "design": 1}
    with sqlite3.connect(db.path) as conn:
        assert not conn.execute(
            "SELECT * FROM embeddings WHERE space='subject' AND id='a'"
        ).fetchall()


def test_vision_and_portable_never_share_a_ranking(library):
    db = library.index
    query = library.encoder.embed("subject", frame())
    query[VISION] = np.eye(1, 768, dtype="<f4")[0]
    db.upsert(SUB, query, b"one")
    assert db.search("subject", query, "", 3, 0)[0].encoder == VISION
    db.upsert(replace(SUB, asset_id="b", product_id="p2"), {SUBJECT: query[SUBJECT]}, b"two")
    hits = db.search("subject", query, "", 3, 0)
    assert len(hits) == 2 and {h.encoder for h in hits} == {SUBJECT}


def test_design_palette_layout_and_demo_exclusion(library):
    for name, bg, x in (("b", "#b1d8ff", 185), ("c", "#ffd19e", 35)):
        library.add(replace(ART, asset_id=name, category="背包"), frame(bg, x), None)
    library.add(replace(ART, asset_id="d", demo=True), frame(), None)
    assert library.search("design", frame("#ffd19e", 35), "", 1)[0].asset.asset_id == "c"
    query = frame("white", 185)
    for style, ident in [(Style.WARM, "a"), (Style.COOL, "b")]:
        hits = library.search("design", query, "随行杯", 6, style)
        assert hits[0].asset.asset_id == ident
        assert all(not h.asset.demo for h in hits)
    library.index.remove("subject", "a")
    library.add(replace(SUB, demo=True), frame(), LocalVision(None))
    assert not library.search("subject", frame(), "背包", 4)


def test_manifest_requires_explicit_approval_contained_path_and_known_fields(library, tmp_path):
    folder = tmp_path / "import"
    folder.mkdir()
    frame().save(folder / "sample.png")
    frame().save(tmp_path / "outside.png")
    row = Record(
        space="design",
        id="new",
        product_id="p2",
        title="冷调",
        category="水杯",
        file="sample.png",
        approved=True,
    )
    for change in (
        {"approved": False},
        {"file": "../outside.png"},
        {"id": "demo-abc"},
        {"file": "https://example.com/test.png"},
    ):
        with pytest.raises(StudioError):
            import_records(library, None, folder, [row.model_copy(update=change)])
    with pytest.raises(StudioError):
        import_records(library, None, folder, [row, row])
    assert library.index.counts()["design"] == 1
    import_records(library, None, folder, [row])
    assert library.index.counts()["design"] == 2


class Stores:
    def __init__(self):
        self.calls = []

    def find(self, category):
        self.calls.append(category)
        return [Product("品牌店铺", "水杯", "https://example.org/sku", "other", ("photo",))]

    def photos(self, urls):
        assert urls == ["photo"]
        self.calls.append(urls)
        return {"photo": frame("#bbddff", 32, "#302311").convert("RGB")}


def test_local_tools_scope_and_stream(tmp_path, library):
    stores = Stores()
    cfg = Settings(data=tmp_path, shopping=True)
    with TestClient(
        create_app(cfg, vision=LocalVision(None), library=library, research=ReferenceSearch(stores))
    ) as api:
        for prompt, steps in (
            ("商品名是水杯，只查设计库", ["search_designs", "analyze_references"]),
            ("只查主体库，不要生成", ["search_subjects", "analyze_references"]),
            ("商品名是背包，只查主体库", ["search_subjects"]),
            ("只分析底图，不要搜索", []),
            ("离线混合检索，先别出图", ["search_subjects", "search_designs", "analyze_references"]),
        ):
            response = api.post("/api/chat", files=attachment(), data={"message": prompt})
            assert response.status_code == 200, response.text
            turn = response.json()["turns"][-1]
            assert not turn["job"] and tools(turn["run"]) == ["inspect_product", *steps]
        run = turn["run"]
        assert not stores.calls and not api.get("/api/jobs").json()
        assert {s["library"] for s in run["report"]["samples"]} == {"subject", "design"}
        for i, s in enumerate(run["report"]["samples"]):
            assert not s["url"] and 0 < s["similarity"] <= 1
            assert api.get(f"/api/runs/{run['id']}/references/{i}").status_code == 200
        stream = api.get(f"/api/runs/{run['id']}/events").text
        assert "search_subjects" in stream and "search_designs" in stream
        assert "素材标题" not in stream and "private.png" not in stream
        skipped = api.post(
            "/api/chat", files=attachment(), data={"message": "只查主体库", "search": "false"}
        )
        assert tools(skipped.json()["turns"][0]["run"]) == ["inspect_product"]
        assert library.index.counts() == {"subject": 1, "design": 1}


def test_native_hybrid_merges_three_sources_and_renders(tmp_path, library):
    stores = Stores()
    config = Settings(
        data=tmp_path,
        shopping=True,
        native_tools=True,
        chat_url="https://model.example/chat",
        chat_model="test",
        chat_key="secret-key",
    )
    calls = []
    steps = [
        "search_designs",
        "search_products",
        "search_subjects",
        "analyze_references",
        "create_product_set",
    ]

    def reply(req):
        body = json.loads(req.content)
        assert not any(
            token in str(body)
            for token in ["素材标题", "private.png", "secret-key", "example.org", str(tmp_path)]
        )
        names = {item["function"]["name"] for item in body["tools"]}
        name = steps[len(calls)]
        assert name in names
        assert names == (set(steps[:3]) - set(calls) if len(calls) < 3 else {name})
        calls.append(name)
        params = {"top_k": 2, "style": "warm"} if name == "search_designs" else {}
        tool = {
            "type": "function",
            "id": "t",
            "function": {"name": name, "arguments": json.dumps(params)},
        }
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [tool]}}]})

    with TestClient(
        create_app(
            config,
            vision=LocalVision(None),
            library=library,
            research=ReferenceSearch(stores),
            provider=ModelProvider(config, transport=httpx.MockTransport(reply)),
        )
    ) as api:
        res = api.post(
            "/api/runs", files=attachment(), data={"message": "商品名是水杯，混合检索后生成一套"}
        )
        assert res.status_code == 202, res.text
        data = res.json()
        rid = data["turns"][0]["run"]["id"]
        assert "RUN_FINISHED" in api.get(f"/api/runs/{rid}/events").text
        turn = api.get("/api/threads/" + data["id"]).json()["turns"][0]
        assert calls == steps and tools(turn["run"]) == ["inspect_product", *steps]
        assert stores.calls == ["随行杯", ["photo"]]
        job = turn["job"]
        assert job["state"] == "done"
        plan = job["plan"]
        samples = plan["references"]["samples"]
        assert {s["library"] for s in samples} == {None, "subject", "design"}
        assert plan["brief"]["style"] == "warm" and len(plan["shots"]) == 4
        assert "素材标题" not in str(plan["shots"])
        assert api.get("/api/jobs/" + job["id"] + "/files/reference-2.jpg").status_code == 200


def test_market_no_download_preserves_local_and_reports(tmp_path, library):
    class Market:
        def search(self, subject):
            return [Product("京东", "sample", "https://example.org/sku", "", ("photo",))], [
                PlatformReport(platform="京东", status="ready", candidates=1)
            ]

        def photos(self, urls):
            assert urls == ["photo"]
            raise OSError()

    cfg = Settings(
        data=tmp_path,
        shopping=True,
        markets=MarketSettings(jd=True, onebound_key="test", onebound_secret="test"),
    )
    research = ReferenceSearch(Stores(), markets=Market())
    with TestClient(
        create_app(cfg, library=library, vision=LocalVision(None), research=research)
    ) as api:
        r = api.post(
            "/api/chat",
            files=attachment(),
            data={"message": "商品名是水杯，混合检索京东，只分析不要出图"},
        )
        run = r.json()["turns"][0]["run"]
        assert tools(run) == [
            "inspect_product",
            "search_subjects",
            "search_designs",
            "search_products",
            "analyze_references",
        ]
        assert run["report"]["platforms"][0]["status"] == "unavailable"
        assert {s["library"] for s in run["report"]["samples"]} == {"subject", "design"}


def test_explicit_scope_and_index_switch(tmp_path, library):
    stores = Stores()
    settings = Settings(data=tmp_path, shopping=True)
    for enabled in (True, False):
        with TestClient(
            create_app(
                replace(settings, vector_search=enabled),
                vision=LocalVision(None),
                research=ReferenceSearch(stores),
                library=library,
            )
        ) as api:
            result = api.post(
                "/api/chat",
                files=attachment(),
                data={"message": "商品名是水杯，只查设计库，分析电商平台的海报，先不出图"},
            )
            run = result.json()["turns"][0]["run"]
            assert tools(run) == (
                ["inspect_product", "search_designs", "analyze_references"]
                if enabled
                else ["inspect_product"]
            )
            assert not stores.calls
    with TestClient(
        create_app(
            settings, vision=LocalVision(None), research=ReferenceSearch(stores), library=library
        )
    ) as api:
        res = api.post(
            "/api/chat",
            files=attachment(),
            data={"message": "商品名是水杯，只搜索品牌目录的同类商品"},
        )
        assert tools(res.json()["turns"][0]["run"]) == [
            "inspect_product",
            "search_products",
            "analyze_references",
        ]


def test_native_rejects_paths_limits_and_repeated_queries(tmp_path, library):
    cfg = Settings(
        data=tmp_path,
        native_tools=True,
        chat_model="test",
        chat_url="https://model.example/chat",
        chat_key="test",
    )
    answers = []

    def reply(req):
        name, args = answers.pop(0)
        call = {
            "type": "function",
            "id": "t",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})

    with TestClient(
        create_app(
            cfg,
            vision=LocalVision(None),
            library=library,
            provider=ModelProvider(cfg, transport=httpx.MockTransport(reply)),
        )
    ) as api:
        for args in (
            {"file": "file.jpg"},
            {"url": "https://example.org"},
            {"top_k": 7},
            {"top_k": True},
        ):
            answers.append(("search_subjects", args))
            res = api.post("/api/chat", files=attachment(), data={"message": "只查主体库"})
            assert res.status_code == 422 and not answers
        answers.extend([("search_subjects", {}), ("search_subjects", {})])
        res = api.post("/api/chat", files=attachment(), data={"message": "双库检索"})
        assert res.status_code == 422 and not answers
        assert not api.get("/api/jobs").json()


def test_one_failed_branch_preserves_others_and_excludes_duplicates(tmp_path, library, monkeypatch):
    library.add(replace(ART, asset_id="dup"), frame("#ffd19e", 185), None)
    original = library.encoder.embed

    def encode(space, *args):
        if space == "subject":
            raise RuntimeError("secret-provider-diagnostics")
        return original(space, *args)

    monkeypatch.setattr(library.encoder, "embed", encode)
    with TestClient(
        create_app(
            Settings(data=tmp_path),
            vision=LocalVision(None),
            library=library,
            research=ReferenceSearch(Stores()),
        )
    ) as api:
        res = api.post("/api/chat", files=attachment(), data={"message": "只查本地双库，先分析"})
        assert "secret-provider-diagnostics" not in res.text
        run = res.json()["turns"][0]["run"]
        assert any(
            e.get("name") == "search_subjects" and e.get("status") == "warning"
            for e in run["events"]
        )
        assert run["report"]["candidates"] == 2
        assert [s["library"] for s in run["report"]["samples"]] == ["design"]
