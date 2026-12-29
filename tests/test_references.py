import base64
import io
import json
import time
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.retrieval.research import (
    ReferenceSearch,
    adapt,
    art_direction,
    copy_signal,
    pixels,
)
from app.application.usecases.conversation import local_direction
from app.domain.design.models import Brief, Profile, StudioError, Style
from app.domain.retrieval.references import KEYWORDS, Product, category_for
from app.infrastructure.commerce.shops import COLLECTIONS, Storefronts, shop_image
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


def scene(x, base="#efd1a4", color="#563836"):
    im = Image.new("RGB", (600, 600), base)
    ImageDraw.Draw(im).rounded_rectangle((x, 70, x + 170, 530), 25, fill=color)
    return im


def data(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def sample(title):
    return Product(
        "Mock",
        title,
        "https://store.example/products/" + title,
        "Never copy this. 72 hours of playback.",
        (title,),
    )


def design(name="头戴式耳机", **brief):
    p = Profile(
        name=name,
        category="未确认",
        color="蓝色",
        method="测试",
        source="测试",
        original_size=(600, 600),
    )
    return DesignAgent(None, False).plan(Brief(**brief), p, scene(130))


class Catalog:
    def __init__(self):
        self.queries = []

    def find(self, category):
        self.queries.append(category)
        return [sample(i) for i in ["A", "B", "C", "D"]]

    def photos(self, urls):
        return {
            "A": scene(51),
            "B": scene(51),
            "C": scene(110, color="navy"),
            "D": scene(380, "#acc4f1"),
        }


def test_filters_and_analysis(tmp_path):
    assert set(COLLECTIONS) == set(KEYWORDS)
    assert category_for("蓝牙入耳式耳机") == "入耳式耳机"
    assert category_for("无线头戴式耳机") == "头戴式耳机"
    assert category_for("mist", "未确认") == ""
    assert pixels(scene(20), {})[0] == "居左"
    assert pixels(scene(399), {})[0] == "居右"
    assert copy_signal(sample("A"), ["FRESH DESIGN", "SOFT TEXTURE"]) == ("设计细节", "图片文字")
    plan = design(auto_style=True)
    inspect = lambda _, imgs: [{"distance": n / 10, "lines": []} for n in range(len(imgs))]
    plan.references = ReferenceSearch(Catalog(), inspect).run(
        plan, scene(90).convert("RGBA"), tmp_path, lambda *_: None
    )
    study = plan.references
    assert study.status == "ready" and study.visual_ranked and study.ocr
    assert {s.title for s in study.samples} == {"A", "C", "D"}
    assert study.layout == "left" and study.lighting == "柔和暖调"
    assert study.copy_type == "参数说明"
    before = plan.shots[2].text.model_copy()
    adapt(plan)
    assert plan.brief.style == Style.WARM
    assert plan.shots[2].text == before
    assert "蓝色" not in str(plan.shots)
    assert "72" not in str(plan.shots)
    prompt = art_direction(plan, "")
    assert (
        "top right" in prompt
        and "warm" in prompt
        and "72" not in prompt
        and "store.example" not in prompt
    )
    assert (tmp_path / "reference-0.jpg").exists()


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/a.png",
        "https://cdn.shopify.com.evil.example/s/files/product.jpg",
        "https://cdn.shopify.com/s/files/../x.jpg",
        "https://cdn.shopify.com/s/files/x.jpg?url=token",
        "http://cdn.shopify.com/s/files/x.jpg",
    ],
)
def test_reject_untrusted_images(url):
    assert not shop_image(url)


def test_public_queries_only_and_partial_failure():
    calls = []

    def reply(req):
        assert req.method == "GET" and not req.content and "authorization" not in req.headers
        calls.append(req.url.host)
        if req.url.host == "www.skullcandy.com":
            return httpx.Response(503)
        if req.url.host == "cdn.shopify.com":
            return httpx.Response(200, content=data(scene(50)))
        return httpx.Response(
            200,
            json={
                "products": [
                    {
                        "title": "Test",
                        "handle": "test",
                        "images": [
                            {"src": "https://cdn.shopify.com/s/files/test.jpg?v=12"},
                            {"src": "https://bad.example/test.jpg"},
                        ],
                    }
                ]
            },
        )

    shops = Storefronts(transport=httpx.MockTransport(reply))
    entries = shops.find("头戴式耳机")
    assert len(entries) == 1 and len(entries[0].images) == 1
    assert len(shops.photos(entries[0].images)) == 1
    assert sorted(calls) == ["cdn.shopify.com", "www.jlab.com", "www.skullcandy.com"]


def post(c, prompt, thread=None, search=True, **options):
    files = {} if thread else {"image": ("photo.png", data(scene(120)), "image/png")}
    res = c.post(
        "/api/chat",
        data={"thread": thread or "", "message": prompt, "search": str(search), **options},
        files=files,
    )
    assert res.status_code == 200, res.text
    topic = res.json()
    for _ in range(160):
        job = topic["turns"][-1]["job"]
        assert job["state"] != "failed", job
        if job["state"] == "done":
            return topic["id"], job
        time.sleep(0.06)
        topic = c.get("/api/threads/" + topic["id"]).json()
    pytest.fail("timeout")


def test_natural_product_request():
    assert local_direction("给这款蓝色随行杯做一套图", True, None).name == "蓝色随行杯"
    assert local_direction("为这件商品生成一套图", True, None).name == ""
    assert local_direction("为这副入耳式耳机设计一组海报", True, None).name == "入耳式耳机"


def test_missing_visual_distance_is_not_an_exact_match(tmp_path):
    readings = [{"distance": 0.4}, {}, {"distance": 0.15}, {"distance": 0.65}]
    study = ReferenceSearch(Catalog(), lambda *_: readings).run(
        design(), scene(90).convert("RGBA"), tmp_path, lambda *_: None
    )
    assert study.samples[0].title == "C"


def test_image_only_with_chat_and_image_models(tmp_path):
    catalog = Catalog()
    cfg = Settings(
        data=tmp_path,
        shopping=True,
        chat_url="https://example.invalid/chat",
        chat_model="chat-test",
        chat_key="fake-chat-secret",
        image_url="https://example.invalid/images",
        image_model="image-test",
        image_key="fake-image-secret",
    )
    prompts = []

    def reply(req):
        if req.url.path == "/chat":
            # 即使纯文字模型误判为追问，只发底图也应按默认流程出图。
            content = json.dumps({"action": "answer", "answer": "请介绍商品"})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        prompts.append(json.loads(req.content)["prompt"])
        encoded = base64.b64encode(data(scene(90))).decode()
        return httpx.Response(200, json={"data": [{"b64_json": encoded}]})

    class CupVision(LocalVision):
        def analyze(self, *args):
            profile, subject = super().analyze(*args)
            profile.name = profile.category = "水杯"
            return profile, subject

    app = create_app(
        cfg,
        vision=CupVision(None),
        provider=ModelProvider(cfg, transport=httpx.MockTransport(reply)),
        research=ReferenceSearch(catalog),
    )
    with TestClient(app) as c:
        _, job = post(c, "", model_id="chat")
        assert catalog.queries == ["随行杯"] and job["plan"]["references"]["status"] == "ready"
        # The reference lighting remains warm. In auto mode the P11 director picks
        # the final palette for this cup, independently of reference lighting.
        assert job["plan"]["references"]["lighting"] == "柔和暖调"
        production = job["plan"]["production"]
        assert production["director"]["palette"] == production["shoot"]["palette"] == "jade"
        assert len(prompts) == 1 and "top right" in prompts[0] and "sage and cream" in prompts[0]
        assert not any(s in prompts[0] for s in ("Mock", "store.example", "Never copy", "72 hours"))


def test_end_to_end_references_and_revision(tmp_path):
    catalog = Catalog()
    with TestClient(
        create_app(
            Settings(data=tmp_path, shopping=True),
            vision=LocalVision(None),
            research=ReferenceSearch(catalog),
        )
    ) as c:
        assert not catalog.queries
        prompt = "商品名是蓝色随行杯，清透冷调，卖点是弧形杯身、深蓝色，标题改成「轻松出门」"
        thread, job = post(c, prompt)
        plan = job["plan"]
        assert plan["brief"]["style"] == "cool"
        assert plan["shots"][0]["text"]["headline"] == "轻松出门"
        assert plan["shots"][2]["text"] == {"headline": "弧形杯身", "subtitle": "深蓝色"}
        assert plan["references"]["status"] == "ready" and not plan["references"]["ocr"]

        def get(j, name):
            return c.get("/api/jobs/" + j["id"] + "/files/" + name)

        assert get(job, "reference-0.jpg").status_code == 200
        assert get(job, "reference-3.jpg").status_code == 404
        pack = c.get("/api/jobs/" + job["id"] + "/download")
        with zipfile.ZipFile(io.BytesIO(pack.content)) as archive:
            assert len(archive.namelist()) == 5
            assert json.loads(archive.read("设计方案.json"))["references"] == plan["references"]
            assert all("reference-" not in n for n in archive.namelist())
        _, updated = post(c, "换成暖调影棚", thread)
        assert get(job, "reference-0.jpg").content == get(updated, "reference-0.jpg").content
        assert "暖调影棚" in updated["plan"]["references"]["visual"]
        _, offline = post(c, prompt, search=False)
        assert offline["plan"]["references"] is None
        assert catalog.queries == ["随行杯"]
        assert get(job, "white.jpg").content == get(offline, "white.jpg").content
        for file in ("scene.jpg", "feature.jpg"):
            assert get(job, file).content != get(offline, file).content


def test_outage_keeps_working(tmp_path):
    class Offline(Catalog):
        def find(self, category):
            raise StudioError("untrusted error")

    with TestClient(
        create_app(
            Settings(data=tmp_path, shopping=True),
            vision=LocalVision(None),
            research=ReferenceSearch(Offline()),
        )
    ) as c:
        _, job = post(c, "商品名是背包")
        assert job["plan"]["references"]["status"] == "unavailable"
        assert "untrusted" not in str(job)
        _, other = post(c, "商品名是打印机")
        assert other["plan"]["references"]["status"] == "unknown"
