"""开放品类的 Agent 回归。平台、视觉调用和 MySQL 写入用可检查的本地替身。"""

import io
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.retrieval.search_terms import local_terms, visual_terms
from app.domain.catalog.discovery import SearchTerms
from app.infrastructure.commerce.category_search import CategorySearch
from app.infrastructure.config import Settings
from app.infrastructure.embedding.clip_model import VERSION
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.persistence import mysql_catalog, mysql_sync
from app.infrastructure.vector import semantic_index
from app.infrastructure.vector.candidate_match import CandidateMatcher
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app

SITES = ("taobao", "jd", "amazon")
HOSTS = ("s.taobao.com", "search.jd.com", "www.amazon.com")
CDNS = ("img.alicdn.com", "img13.360buyimg.com", "m.media-amazon.com")
GUESS = {
    "category": "旅行包",
    "english": "travel bag",
    "modifier": "便携",
    "english_modifier": "portable",
    "confidence": 0.92,
}


def picture(i, design=False):
    im = Image.new("RGB", (400, 400), ["#c4ccaa", "#ffdbaa", "#82ccbf"][i] if design else "white")
    box = ImageDraw.Draw(im)
    x = 50 * i + 40
    box.rounded_rectangle((x, 60, x + 170, 340), 20, fill=["#207041", "#007770", "#dd2828"][i])
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class Model:
    """单位向量。前两个商品相似，第三个虽然标题相同但主图完全不同。"""

    def __init__(self, path):
        self.basis = np.eye(512, dtype=np.float32)

    def images(self, photos):
        return np.stack(
            [
                self.basis[
                    1 if im.convert("RGB").getpixel((im.width // 2, im.height // 2))[0] > 190 else 0
                ]
                for im in photos
            ]
        )

    def texts(self, prompts):
        return np.stack([self.basis[3]] * len(prompts))

    def prototypes(self):
        return self.basis[4:25], self.basis[2:3], self.basis[3:4]


class Sites:
    def __init__(self):
        self.queries = []

    def factory(self, data):
        return CategorySearch(
            data, transport=httpx.MockTransport(self.respond), pause=lambda _: None
        )

    def respond(self, r):
        assert r.method == "GET" and not r.content and "authorization" not in r.headers
        if r.url.path == "/robots.txt":
            return httpx.Response(404)
        host = r.url.host
        if r.url.path in ("/s", "/Search", "/search"):
            self.queries.append((host, list(r.url.params.values())))
            links = [
                '<a href="//item.taobao.com/item.htm?id=123456">item</a>',
                '<div data-sku="762943"></div>',
                '<div data-component-type="s-search-result" data-asin="B012345678"></div>',
            ]
            return httpx.Response(200, text=links[HOSTS.index(host)])
        if host in CDNS:
            i = CDNS.index(host)
            detail = r.url.path == "/detail.png"
            # 错类商家详情图单独看会通过，必须随不合格主图一起排除。
            return httpx.Response(200, content=picture(0 if detail and i == 2 else i, detail))
        i = ("item.taobao.com", "item.jd.com", "www.amazon.com").index(host)
        title = "Travel Bag" if i == 2 else "帆布旅行包"
        main = ("J_ImgBooth", "spec-img", "landingImage")[i]
        zone = ("J_DivItemDesc", "J-detail-content", "aplus")[i]
        return httpx.Response(
            200,
            text=f'<title>{title}</title><img id="{main}" src="https://{CDNS[i]}/main.png"><div id="{zone}"><img data-src="https://{CDNS[i]}/detail.png"></div>',
        )


@pytest.fixture
def system(tmp_path, monkeypatch):
    sites = Sites()
    writes = []
    calls = []
    cfg = Settings(
        data=tmp_path,
        shopping=True,
        discovery=SITES,
        market_ingest=SITES,
        mysql_ingest=True,
        reference_model="glm-4.6v-flash",
        reference_url="https://test.example/chat/completions",
        reference_key="placeholder",
        image_url="https://test.example/images/generations",
        image_model="glm-image",
        image_key="placeholder",
    )

    def api(r):
        body = json.loads(r.content)
        assert "messages" in body
        parts = body["messages"][0]["content"]
        assert "机密" not in str(parts)
        if "识别图中" in parts[0]["text"]:
            calls.append("category")
            fields = GUESS
        else:
            calls.append("layout")
            fields = {
                "reference": 1,
                "anchor": "right",
                "height": 90,
                "light": "warm",
                "typography": "stack",
                "foreground": "empty",
                "emphasis": "feature",
            }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(fields)}}]})

    def save(db, offer, photos):
        writes.append((offer.product, photos))

    monkeypatch.setattr(mysql_catalog, "connect", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(mysql_catalog, "save", save)
    monkeypatch.setattr(semantic_index, "ClipModel", Model)
    provider = ModelProvider(cfg, httpx.MockTransport(api))
    with TestClient(
        create_app(
            cfg, provider=provider, vision=LocalVision(None), discovery_factory=sites.factory
        )
    ) as client:

        def submit(prompt="机密，只搜同类商品，先别出图", mode="auto", online=True):
            res = client.post(
                "/api/chat",
                data={
                    "message": prompt,
                    "chat_model_id": "local",
                    "image_model_id": "image" if online else "local",
                    "search_mode": mode,
                },
                files={"image": ("secret.png", picture(0), "image/png")},
            )
            assert res.status_code == 200, res.text
            return res.json()["turns"][-1]

        yield submit, sites, writes, calls


def test_open_discovery_first_round_and_local_reuse(system, tmp_path):
    submit, sites, writes, calls = system
    turn = submit()
    report = turn["run"]["report"]
    assert calls == ["category", "layout"]
    assert report["category"] == "旅行包"
    assert [p["candidates"] for p in report["platforms"]] == [1, 1, 0]
    assert report["platforms"][2]["rejected"] == 2
    assert sites.queries == list(
        zip(HOSTS, [["便携旅行包"], ["便携旅行包"], ["portable travel bag"]], strict=True)
    )
    assert {r["similarity"] for r in report["samples"]} == {1.0}
    assert {p.platform for p, _ in writes} == {"taobao", "jd"}
    assert all([img.role for img in photos] == ["main", "detail"] for _, photos in writes)
    index = semantic_index.SemanticIndex(tmp_path, tmp_path)
    assert index.counts() == {"subject": 2, "design": 2}
    assert len(mysql_sync.completed(index)) == 4
    with index.connect() as db:
        assert (
            db.execute("SELECT count(*) FROM embeddings WHERE encoder=?", (VERSION,)).fetchone()[0]
            == 4
        )
    # 无批量 NPZ 的空库，重新加载后也能通过图片反推出新类别。
    img = Image.open(io.BytesIO(picture(0)))
    assert index.prepare_query(img, img, "", "", "").category == "旅行包"
    sites.queries.clear()
    calls.clear()
    turn = submit("商品名是旅行包，帮我做一套商品图", online=False)
    assert not sites.queries and not calls and len(writes) == 2
    assert turn["job"]["state"] == "done" and len(turn["job"]["plan"]["shots"]) == 4
    refs = turn["job"]["plan"]["references"]
    assert {s["library"] for s in refs["samples"]} == {"subject", "design"}
    assert refs["art"] and refs["category"] == "旅行包"
    submit(mode="web")
    assert index.counts() == {"subject": 2, "design": 2} and len(mysql_sync.completed(index)) == 4


def test_local_recognition_of_new_category_overrides_unrelated_class(system, monkeypatch):
    submit, sites, writes, calls = system
    submit()
    sites.queries.clear()
    calls.clear()
    original = LocalVision.analyze

    def recognize_lamp(self, path, photo, name):
        profile, cut = original(self, path, photo, name)
        profile.category = profile.name = "台灯"
        return profile, cut

    monkeypatch.setattr(LocalVision, "analyze", recognize_lamp)
    # 即使用同一测试图，台灯也不能复用类别不同的旅行包素材。
    turn = submit(online=False)
    assert turn["run"]["report"]["category"] == "台灯"
    assert sites.queries == list(zip(HOSTS, [["台灯"], ["台灯"], ["desk lamp"]], strict=True))
    assert not calls and len(writes) == 2


def test_no_persistence_and_offline(system, tmp_path):
    submit, sites, writes, calls = system
    turn = submit("只搜同类商品，不要入库，先别出图")
    assert turn["run"]["report"]["status"] == "ready"
    assert not writes and not (tmp_path / "visual-library.sqlite3").exists()
    calls.clear()
    sites.queries.clear()
    submit("只查本地双库，先分析", mode="local")
    assert not sites.queries and not calls


def test_mysql_failure_keeps_current_references_and_retries(system, tmp_path, monkeypatch):
    submit, sites, writes, _ = system
    with monkeypatch.context() as m:

        def fail(*args):
            raise OSError("credential must not appear")

        m.setattr(mysql_catalog, "connect", fail)
        turn = submit()
        assert "credential" not in str(turn) and "MySQL 不可用" in str(turn)
        assert turn["run"]["report"]["status"] == "ready"
        assert not (tmp_path / "visual-library.sqlite3").exists()
    submit()
    assert len(writes) == 2 and len(sites.queries) == 6


@pytest.mark.parametrize(
    "value",
    [
        "../旅行包",
        "钥匙?token=z",
        "电话123456",
        "私密账号",
        "只搜同类商品",
        "x://test",
        "未知",
        "secret password",
    ],
)
def test_terms_reject_unsafe_values(value):
    with pytest.raises(ValueError):
        SearchTerms(category=value)


def test_dynamic_terms_and_accessory_ambiguity():
    assert not local_terms("", "只搜同类商品，先别出图")
    assert local_terms("", "给这款电动牙刷做一套商品图").term("amazon") == "electric toothbrush"
    explicit = local_terms("", "给这款折叠旅行餐具做套图")
    assert explicit.category == "旅行餐具" and explicit.term("jd") == "折叠旅行餐具"
    provider = SimpleNamespace(
        discover_terms=lambda image: SearchTerms(category="旅行餐具", english="travel cutlery")
    )
    resolved, _ = visual_terms(provider, None, explicit)
    assert resolved.term("amazon") == "foldable travel cutlery"
    assert local_terms("", "给这款台灯做套图").category == "台灯"
    assert not SearchTerms(category="tea").matches("Steak Knife", "")
    terms = SearchTerms(category="旅行包", english="travel bag")
    assert terms.matches("Large Travel Bags", "")
    assert not terms.matches("Wireless keyboard", "")


@pytest.mark.parametrize(
    "wrong",
    [{"confidence": 0.1}, {"category": "a/b"}, {"host": "private"}, {"english": "send password"}],
)
def test_malformed_or_low_confidence_cannot_initiate_lookup(wrong):
    provider = SimpleNamespace(
        cfg=SimpleNamespace(reference_model="glm-4.6v-flash", reference_key="", reference_url=""),
        request=lambda *args: {
            "choices": [{"message": {"content": json.dumps({**GUESS, **wrong})}}]
        },
    )
    assert not ModelProvider.discover_terms(provider, Image.new("RGB", (400, 400)))


def test_conflicting_class_and_coupon_are_rejected():
    basis = np.eye(512)
    m = CandidateMatcher(None, Image.new("RGB", (400, 400)), Image.new("RGBA", (400, 400)))
    m.target = basis[0]
    m.index = SimpleNamespace(classes=basis[1:2])
    m.model = True
    frame = SimpleNamespace(role="主图")
    assert m._match(frame, basis[1], 0.73, {}) is None
    assert m._match(frame, basis[0], 0.98, {"lines": ["优惠券"]}) is None
