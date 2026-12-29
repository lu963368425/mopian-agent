"""离线合同测试。合成图片、独立数据目录，不请求真实的付费平台。"""

import base64
import io
import json
import time
import zipfile
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.retrieval.research import ReferenceSearch
from app.domain.design.models import Brief
from app.domain.retrieval.references import Product
from app.infrastructure.commerce.marketplaces import Marketplaces, image_url, parse_details, preview
from app.infrastructure.config import MarketSettings, Settings
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app

CREDENTIALS = {
    "onebound_key": "fake-ob-app",
    "onebound_secret": "fake-ob-private",
    "scrapely_key": "fake-scrapely-private",
}
ON = {"taobao": True, "jd": True, "amazon": True}
DRAFT = {"revision": 0, "settings": {**ON, **CREDENTIALS}}
API = "/api/models/markets"
JD = "https://img13.360buyimg.com/n1/jfs/photo.jpg"
TB = "https://img.alicdn.com/imgextra/item.jpg"
AM = "https://m.media-amazon.com/images/I/product.jpg"
ASIN = "B000000123"


def photo(n=0):
    bg = ["white", "#fcf1db", "#eff5ee", "#fec591", "#99cdea", "#c9afda"][n]
    pic = Image.new("RGB", (520, 520), bg)
    x = 35 + (n % 3) * 130
    ImageDraw.Draw(pic).rounded_rectangle((x, 40, x + 170, 475), radius=24, fill="#113550")
    buf = io.BytesIO()
    pic.save(buf, "PNG")
    return buf.getvalue()


def reply(req):
    path = req.url.path
    if req.url.host == "api-gw.onebound.cn":
        assert req.url.params["key"] == CREDENTIALS["onebound_key"]
        assert req.url.params["secret"] == CREDENTIALS["onebound_secret"]
        is_jd = path.startswith("/jd/")
        token = JD if is_jd else "1497108885581726339"
        if path.endswith("/upload_img/"):
            assert req.method == "POST" and "imgcode" not in req.url.params
            raw = base64.b64decode(parse_qs(req.content.decode())["imgcode"][0], validate=True)
            assert Image.open(io.BytesIO(raw)).size == (768, 768)
            result = {"status": "1", "name": token}
        elif path.endswith("/item_search_img/"):
            assert req.url.params["imgid"] == token
            item = {
                "title": "仅供参考 9000ml",
                "pic_url": JD + ".dpg" if is_jd else TB,
                "detail_url": "https://item.jd.com/10097677003555.html"
                if is_jd
                else "https://item.taobao.com/item.htm?id=728728804042&tracking=1",
            }
            result = [item, item]
        elif path == "/tglobal/item_get/":
            assert req.url.params["num_iid"] == "728728804042"
            result = {
                "desc": '<img src="//img.alicdn.com/imgextra/detail.jpg"><img src="http://localhost/leak.png">'
            }
        else:
            assert path == "/jd/item_get_desc/"
            assert req.url.params["num_iid"] == req.url.params["main_sku_id"] == "10097677003555"
            result = {"desc": '<img data-lazyload="http://img10.360buyimg.com/imgzone/detail.jpg">'}
        return httpx.Response(200, json={"error_code": "0000", "items": {"item": result}})
    if req.url.host == "api.scrapelyserp.com":
        assert req.headers["authorization"] == "Bearer " + CREDENTIALS["scrapely_key"]
        body = json.loads(req.content)
        if path == "/v1/structured/amazon/image-search":
            assert list(body) == ["image_base64"]
            assert Image.open(io.BytesIO(base64.b64decode(body["image_base64"]))).size == (768, 768)
            result = {
                "status": "ok",
                "matches": [
                    {"asin": ASIN, "kind": "visual"},
                    {"asin": "B123456789", "kind": "text"},
                ],
                "products": [
                    {"asin": "B123456789", "image": AM},
                    {"asin": ASIN, "title": "Other brand", "image": AM},
                ],
            }
            return httpx.Response(200, json={"data": {"results": [result]}})
        assert path == "/v1/products" and body == {
            "platform": "amazon",
            "ids": [ASIN],
            "tier": "full",
        }
        return httpx.Response(
            200, json={"results": [{"id": ASIN, "images": [AM, AM.replace("product", "detail")]}]}
        )
    assert "authorization" not in req.headers and not req.url.query and req.method == "GET"
    urls = [
        TB,
        JD,
        AM,
        TB.replace("item", "detail"),
        "https://img10.360buyimg.com/imgzone/detail.jpg",
        AM.replace("product", "detail"),
    ]
    return httpx.Response(200, content=photo(urls.index(str(req.url))))


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/x.jpg",
        "https://img.alicdn.com@attacker.test/a.jpg",
        "https://img.alicdn.com.attacker.test/a.jpg",
        "https://img.alicdn.com/a/%2e%2e/p.png",
        "https://img.alicdn.com:88/a.png",
        "https://img.alicdn.com/a.svg",
        "https://img.alicdn.com/%252fsecret.jpg",
        AM,
        JD,
    ],
)
def test_no_arbitrary_downloads(url):
    assert not image_url("taobao", url)


def test_clean_preview_and_formats():
    pic = Image.new("RGBA", (1024, 900), (25, 65, 88, 0))
    pic.info["exif"] = b"EXIF secret"
    raw = base64.b64decode(preview(pic), validate=True)
    assert b"EXIF secret" not in raw
    assert Image.open(io.BytesIO(raw)).getpixel((360, 300)) == (255, 255, 255)
    assert image_url("jd", JD + ".dpg") == JD
    assert image_url("taobao", TB + "_480x480.jpg?foo=1") == TB
    item = Product("淘宝", "title", "url", "", (TB,))
    result = parse_details(
        "taobao", {"item_imgs": {"item_img": [{"url": TB}, {"url": TB + "x.jpg"}]}}, item
    )
    assert not result.details and result.gallery == (TB + "x.jpg",)


def wait_for_job(client, response):
    assert response.status_code == 200, response.text
    thread = response.json()["id"]
    for _ in range(240):
        job = client.get("/api/threads/" + thread).json()["turns"][-1]["job"]
        assert job["state"] != "failed", job
        if job["state"] == "done":
            return job
        time.sleep(0.06)
    pytest.fail("制图超时")


def test_market_integration(tmp_path, caplog):
    calls = []

    def handler(req):
        calls.append(req.url.host)
        return reply(req)

    settings = Settings(data=tmp_path, shopping=True, markets=MarketSettings(**ON, **CREDENTIALS))
    app = create_app(
        settings, vision=LocalVision(None), market_transport=httpx.MockTransport(handler)
    )
    with TestClient(app) as api:
        result = api.get("/api/models")
        assert set(result.json()) == {"default_id", "models"}
        assert not calls
        files = {"image": ("private.png", photo(), "image/png")}
        response = api.post("/api/chat", files=files, data={"model_id": "auto"})
        job = wait_for_job(api, response)
        study = job["plan"]["references"]
        assert [p["status"] for p in study["platforms"]] == ["ready"] * 3
        assert study["candidates"] == 3
        assert study["layout"] == "center" and "分布不一" in study["composition"]
        assert study["lighting"] == "清透冷调"
        assert [s["role"] for s in study["samples"]] == ["主图"] * 3 + [
            "详情图",
            "详情图",
            "图集辅图",
        ]
        assert calls.count("api-gw.onebound.cn") == 6 and calls.count("api.scrapelyserp.com") == 2
        assert len(calls) == 14
        assert "9000" not in str(job["plan"]["shots"])
        prefix = "/api/jobs/" + job["id"]
        assert api.get(prefix + "/files/reference-5.jpg").status_code == 200
        assert api.get(prefix + "/files/reference-6.jpg").status_code == 404
        pack = api.get(prefix + "/download").content
        with zipfile.ZipFile(io.BytesIO(pack)) as z:
            assert len(z.namelist()) == 5
            plan = z.read("设计方案.json")
            assert json.loads(plan)["references"] == study
        updated = wait_for_job(
            api,
            api.post(
                "/api/chat", data={"thread": response.json()["id"], "message": "换成暖调影棚"}
            ),
        )
        assert updated["plan"]["references"]["samples"] == study["samples"]
        offline = wait_for_job(api, api.post("/api/chat", files=files, data={"search": "false"}))
        assert offline["plan"]["references"] is None and len(calls) == 14
        for secret in CREDENTIALS.values():
            assert secret not in result.text + caplog.text + str(job) + plan.decode() + repr(
                ModelRegistry(settings).resolve().settings
            )
        assert not (tmp_path / ".secrets").exists()
    assert (
        ModelRegistry(settings).resolve().settings.markets.onebound_key
        == CREDENTIALS["onebound_key"]
    )


def test_market_profiles_are_server_only(tmp_path):
    cfg = Settings(data=tmp_path, shopping=True)
    with TestClient(create_app(cfg)) as api:
        assert (
            api.put(API, json=DRAFT, headers={"Origin": "https://bad.example"}).status_code == 403
        )
        res = api.put(API, json=DRAFT)
        assert res.status_code in (404, 405)
        assert "fake-scrapely-private" not in res.text
        assert "markets" not in api.get("/api/config").json()
        for k in ("taobao", "jd", "amazon", "onebound_secret"):
            assert api.post("/api/chat", data={"message": "你好", k: "true"}).status_code == 422
        assert not (tmp_path / ".secrets").exists()


def test_partial_results_and_fallback(tmp_path):
    def partial(req):
        if req.url.path.endswith("item_get/"):
            return httpx.Response(403, text="private-echo")
        if req.url.path.startswith("/jd"):
            return httpx.Response(200, json={"error_code": "4008", "reason": "private-echo"})
        if req.url.host == "api.scrapelyserp.com":
            return httpx.Response(200, json={"data": {"results": [{"status": "no_match"}]}})
        return reply(req)

    m = Marketplaces(MarketSettings(**ON, **CREDENTIALS), httpx.MockTransport(partial))
    prods, reports = m.search(Image.open(io.BytesIO(photo())))
    assert [r.status for r in reports] == ["partial", "unavailable", "empty"]
    assert len(prods) == 1 and not prods[0].details and "private-echo" not in str(reports)

    class Stores:
        def find(self, category):
            return [Product("品牌店铺", "标题", "https://shop.example/item", "", ("picture",))]

        def photos(self, urls):
            return {"picture": Image.open(io.BytesIO(photo()))}

    from app.application.agents.agent import DesignAgent

    img = Image.open(io.BytesIO(photo())).convert("RGBA")
    profile, cut = LocalVision(None).analyze(tmp_path / "file.png", img, "蓝色水杯")
    plan = DesignAgent(None, False).plan(Brief(), profile, img)
    m = Marketplaces(MarketSettings(jd=True, **CREDENTIALS), httpx.MockTransport(partial))
    study = ReferenceSearch(Stores(), markets=m).run(plan, cut, tmp_path, lambda *_: None)
    assert study.status == "ready" and study.platforms[0].platform == "京东"
    assert "品牌店铺" in study.message and study.samples[0].role == "展示图"


def test_model_selects_scoped_market_tool(tmp_path):
    settings = Settings(
        data=tmp_path,
        shopping=True,
        markets=MarketSettings(**ON, **CREDENTIALS),
        chat_model="chat",
        chat_url="https://example.org/chat",
        chat_key="fake-chat-private",
        native_tools=True,
    )
    choices = []
    sources = []

    def choose(req):
        payload = json.loads(req.content)
        choices.append({tool["function"]["name"] for tool in payload["tools"]})
        assert all(secret not in str(payload) for secret in CREDENTIALS.values())
        action = ["search_products", "analyze_references", "create_product_set"][len(choices) - 1]
        args = {}
        if len(choices) == 1:
            args = {"source": "jd"}
            assert payload["tools"][0]["function"]["parameters"]["properties"]["source"][
                "enum"
            ] == ["auto", "jd"]
        if len(choices) == 3:
            summary = json.loads(payload["messages"][-1]["content"])["工具结果"][-1]["result"]
            assert summary["入选图数"] == 2 and summary["色调"] and summary["构图"]
            args = {"headline": summary["色调"] + "随行"}
            assert "9000" not in str(payload) and "360buyimg" not in str(payload)
        call = {
            "type": "function",
            "function": {"name": action, "arguments": json.dumps(args)},
        }
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})

    def market(req):
        if req.method == "POST" or req.url.host == "api-gw.onebound.cn":
            sources.append(req.url.path)
        return reply(req)

    with TestClient(
        create_app(
            settings,
            vision=LocalVision(None),
            provider=ModelProvider(settings, transport=httpx.MockTransport(choose)),
            market_transport=httpx.MockTransport(market),
        )
    ) as api:
        result = api.post(
            "/api/chat",
            files={"image": ("pic.png", photo())},
            data={"message": "参考京东主图做一套图"},
        )
        plan = wait_for_job(api, result)["plan"]
        study = plan["references"]
        assert plan["shots"][0]["text"]["headline"] == study["lighting"] + "随行"
        assert choices == [{"search_products"}, {"analyze_references"}, {"create_product_set"}]
        assert sources == ["/jd/upload_img/", "/jd/item_search_img/", "/jd/item_get_desc/"]
        assert [s["platform"] for s in study["platforms"]] == ["京东"]
        assert settings.markets.enabled_platforms() == list(ON)


def test_mixed_availability_keeps_requested_results(tmp_path):
    settings = Settings(
        data=tmp_path, shopping=True, markets=MarketSettings(jd=True, **CREDENTIALS)
    )
    with TestClient(
        create_app(settings, vision=LocalVision(None), market_transport=httpx.MockTransport(reply))
    ) as client:
        response = client.post(
            "/api/chat",
            data={"message": "只分析淘宝和京东的同类参考图，不要生成"},
            files={"image": ("pic.png", photo())},
        )
        assert response.status_code == 200
        turn = response.json()["turns"][-1]
        run = turn["run"]
        assert not turn["job"] and run["report"]["status"] == "ready"
        assert [r["platform"] for r in run["report"]["platforms"]] == ["京东"]
        steps = [e for e in run["events"] if e["type"] == "TOOL_CALL_RESULT"]
        assert "淘宝检索未启用" in steps[0]["detail"]
        assert steps[-1]["name"] == "analyze_references" and steps[-1]["status"] == "done"


def test_collection_in_the_three_market_agent_loop(tmp_path, caplog):
    from app.application.retrieval.library import VisualLibrary
    from app.infrastructure.commerce.market_queue import MarketQueue
    from app.infrastructure.embedding.visual_encoder import VisualEncoder
    from app.infrastructure.vector.vector_index import SQLiteVectorIndex

    hosts = []

    def transport(req):
        hosts.append(req.url.host)
        return reply(req)

    settings = Settings(
        data=tmp_path,
        shopping=True,
        markets=MarketSettings(**ON, **CREDENTIALS),
        market_ingest=tuple(ON),
    )
    index = SQLiteVectorIndex(tmp_path)
    library = VisualLibrary(index, VisualEncoder())
    queue = MarketQueue(index)
    app = create_app(
        settings,
        vision=LocalVision(None),
        library=library,
        market_transport=httpx.MockTransport(transport),
    )
    with TestClient(app) as client:
        files = {"image": ("buyer-private.png", photo(2), "image/png")}
        prompt = "商品名是随行杯，只搜索淘宝、京东和 Amazon 的同类商品，先别出图"

        def query(text):
            response = client.post("/api/chat", data={"message": text}, files=files)
            assert response.status_code == 200, response.text
            turn = response.json()["turns"][0]
            assert not turn["job"]
            return turn["run"]

        run = query(prompt + "，不要入库")
        assert not any(r.get("ingestion") for r in run["report"]["platforms"])
        assert not index.path.exists()
        hosts.clear()
        run = query(prompt)
        assert len(hosts) == 14
        stats = [r["ingestion"] for r in run["report"]["platforms"]]
        assert all(r["subject"] == r["design"] == 1 and not r["failed"] for r in stats)
        assert any("主体入库 3" in e.get("detail", "") for e in run["events"])
        assert any("向量化平台" in e.get("detail", "") for e in run["events"])
        assert index.counts() == {"subject": 3, "design": 3}
        assert queue.status() == {"jobs": {"ready": 6}, "origins": 6}
        sources = queue.recent()
        assert {(s["platform"], s["role"]) for s in sources} == {
            ("jd", "主图"),
            ("jd", "详情图"),
            ("taobao", "主图"),
            ("taobao", "详情图"),
            ("amazon", "主图"),
            ("amazon", "图集辅图"),
        }
        assert {s["listing_id"] for s in sources} == {"728728804042", "10097677003555", ASIN}
        assert all(s["category"] == "随行杯" for s in sources)
        assert all((s["space"] == "subject") == (s["role"] == "主图") for s in sources)
        with index.connect() as db:
            assert (
                db.execute("SELECT COUNT(*) FROM market_media WHERE png IS NOT NULL").fetchone()[0]
                == 0
            )
            assert db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 6
        second = query(prompt)
        assert all(r["ingestion"]["duplicate"] == 2 for r in second["report"]["platforms"])
        assert all(s["attempts"] == 1 for s in queue.recent())
        assert len(hosts) == 28
        offline = query("商品名是随行杯，只查本地双库，先分析")
        assert len(hosts) == 28
        assert {s["library"] for s in offline["report"]["samples"]} == {"subject", "design"}
        assert queue.status() == {"jobs": {"ready": 6}, "origins": 6}
        for secret in (
            *CREDENTIALS.values(),
            "buyer-private",
            "api-gw.onebound.cn",
            "img.alicdn.com",
        ):
            assert secret.encode() not in index.path.read_bytes()
            assert secret not in str(run["events"]) + caplog.text


@pytest.mark.parametrize("enabled", [False, True])
def test_collection_backend_allowlist(tmp_path, enabled):
    from app.infrastructure.commerce.market_queue import MarketQueue
    from app.infrastructure.vector.vector_index import SQLiteVectorIndex

    cfg = Settings(
        data=tmp_path,
        shopping=True,
        markets=MarketSettings(**ON, **CREDENTIALS),
        vector_search=enabled,
        market_ingest=("jd",),
    )
    index = SQLiteVectorIndex(tmp_path)
    with TestClient(
        create_app(cfg, vision=LocalVision(None), market_transport=httpx.MockTransport(reply))
    ) as api:
        files = {"image": ("private.png", photo(1), "image/png")}
        assert (
            api.post("/api/chat", data={"market_ingest": "amazon"}, files=files).status_code == 422
        )
        result = api.post(
            "/api/chat",
            files=files,
            data={"message": "只查淘宝、京东和 Amazon 的同类参考，先别出图"},
        )
        assert result.status_code == 200, result.text
        reports = result.json()["turns"][0]["run"]["report"]["platforms"]
        assert [r["platform"] for r in reports if r.get("ingestion")] == (
            ["京东"] if enabled else []
        )
        assert {s["platform"] for s in MarketQueue(index).recent()} == (
            {"jd"} if enabled else set()
        )
        assert index.path.exists() == enabled


def test_collect_only_limits_sources_and_never_renders(tmp_path):
    from app.infrastructure.vector.vector_index import SQLiteVectorIndex

    calls = []

    def transport(req):
        calls.append(req.url.path)
        return reply(req)

    settings = Settings(
        data=tmp_path,
        shopping=True,
        markets=MarketSettings(**ON, **CREDENTIALS),
        market_ingest=("jd",),
    )
    files = {"image": ("photo.png", photo(), "image/png")}
    with TestClient(
        create_app(
            settings, vision=LocalVision(None), market_transport=httpx.MockTransport(transport)
        )
    ) as api:
        disabled = api.post(
            "/api/chat", files=files, data={"message": "只采集淘宝的素材入库"}
        ).json()["turns"][0]
        assert "淘宝采集未启用" in disabled["answer"] and not disabled["job"]
        assert calls == []
        prompt = "商品名是随行杯，采集主图和详情图，存入商品主体库和设计库"
        response = api.post("/api/chat", files=files, data={"message": prompt})
        assert response.status_code == 200, response.text
        turn = response.json()["turns"][0]
        assert "主体入库 1" in turn["answer"] and "设计入库 1" in turn["answer"]
        assert not turn["job"] and not api.get("/api/jobs").json()
        assert len(calls) == 5 and sum(path.startswith("/jd/") for path in calls) == 3
        assert SQLiteVectorIndex(tmp_path).counts() == {"subject": 1, "design": 1}
        assert [e["name"] for e in turn["run"]["events"] if e["type"] == "TOOL_CALL_START"] == [
            "inspect_product",
            "search_products",
            "analyze_references",
        ]
