"""使用构造的商品页、归档和 HTTP 替身，不接触外部站点或用户库。"""

import io
import json
import plistlib
import socket
from email.message import EmailMessage

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.domain.catalog.catalog import FileRejected
from app.infrastructure.commerce.market_queue import MarketQueue
from app.infrastructure.commerce.page_archive import ArchiveCatalog
from app.infrastructure.commerce.product_pages import listing, parse_page
from app.infrastructure.commerce.public_catalog import PublicCatalog
from app.infrastructure.config import Settings
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app
from scripts import collect_products

TB = "https://item.taobao.com/item.htm?id=123456&skuId=765432"
JD = "https://item.jd.com/product/Abcd_123456.html"
AM = "https://www.amazon.com/dp/B012345678"
TB_IMG = "https://img.alicdn.com/i/product.jpg"
JD_IMG = "https://img10.360buyimg.com/n1/jfs/green.jpg"
AM_IMG = "https://m.media-amazon.com/images/I/cup.jpg"
TB_ART = "https://img.alicdn.com/i/detail.jpg"
JD_ART = "https://img13.360buyimg.com/sku/design.jpg"
AM_ART = "https://m.media-amazon.com/images/S/aplus-media-library/design.jpg"
CSS = "https://sku-market-gw.jd.com/css/pc/987654.css"
PAGES = {
    TB: f"""<title>陶瓷水杯</title><div class="mainPic--abc"><img id="J_ImgBooth" src="{TB_IMG}_80x80.jpg"></div>
        <div id="J_DivItemDesc"><img data-ks-lazyload="{TB_ART}?tracking=hello">
        <div class="recommend"><img src="https://img.alicdn.com/i/not-a-product.jpg"></div></div>""",
    JD: f"""<title>京东</title><script>var product={{skuid:987654,other:1}}</script>
        <div class="sku-name">绿杯（Cup） 绿色水杯</div>
        <div class="preview-wrap"><img id="spec-img" src="//img10.360buyimg.com/n4/s114x114_jfs/green.jpg"></div>
        <div id="J-detail-content"><div cssurl="{CSS}?t=1"></div></div>
        <img src="//img11.360buyimg.com/user/comment.jpg">""",
    AM: f"""<title>Amazon.com</title><span id="productTitle">Green cup</span>
        <a id="bylineInfo">Visit the Mint Store</a><div id="altImages"><img src="{AM_IMG.replace(".jpg", "._AC_100_.jpg")}"></div>
        <img id="landingImage" data-a-dynamic-image='{{"{AM_IMG}":[600,600],"https://m.media-amazon.com/images/I/thumb.jpg":[120,120]}}'>
        <div id="aplus"><img data-src="{AM_ART}"><div class="comparison"><img src="https://m.media-amazon.com/other.jpg"></div></div>
        <meta property="product:price:amount" content="25.99"><meta property="product:price:currency" content="USD">""",
}


def picture(bg="white", x=90):
    frame = Image.new("RGB", (400, 400), bg)
    ImageDraw.Draw(frame).rounded_rectangle((x, 55, x + 158, 332), radius=27, fill="#1c8075")
    buf = io.BytesIO()
    frame.save(buf, "JPEG", quality=92)
    return buf.getvalue()


@pytest.mark.parametrize(
    "address",
    [
        "https://item.taobao.com.evil.test/item.htm?id=123456",
        "http://item.jd.com/12345.html",
        "https://127.0.0.1/12345.html",
        "https://me@item.jd.com/12345.html",
        "https://item.jd.com:8443/12345.html",
        "https://www.amazon.com/dp/something",
        "https://item.taobao.com/item.htm?id=123456&id=777777",
        "https://item.jd.com/%2e%2e/12345.html",
    ],
)
def test_untrusted_urls_never_reach_transport(address):
    client = PublicCatalog(httpx.MockTransport(lambda _: pytest.fail("不应联网")))
    with pytest.raises(FileRejected, match="invalid_url"):
        client.page(address)
    with pytest.raises(FileRejected, match="unsafe_image"):
        client.photo("jd", address)
    client.close()


def test_identity_and_structured_fallback():
    assert listing(TB + "&spm=not-public#account").url == TB
    assert (
        listing("https://item.m.jd.com/product/12345.html?x=y").url
        == "https://item.jd.com/12345.html"
    )
    assert listing("https://www.amazon.com/cup/dp/B012345678/ref=ad?token=s").url == AM
    product = {
        "@type": "Product",
        "name": "绿色水杯",
        "brand": {"name": "薄荷"},
        "image": [{"contentUrl": TB_IMG}],
        "description": "冬日新品",
        "offers": {"price": 99, "priceCurrency": "CNY"},
    }
    page = parse_page(
        listing(TB),
        f'<script type="application/ld+json">{json.dumps({"@graph": [product]})}</script>',
    )
    row = page.record("", 3, 6, True)
    assert row.sku_id == "765432" and row.title == "绿色水杯" and row.brand == "薄荷"
    assert row.main_images == [TB_IMG] and row.detail_images == []
    assert page.extra() == {"price": "99", "currency": "CNY", "description": "冬日新品"}


def test_three_sites_to_real_temporary_vectors(tmp_path, monkeypatch, capsys):
    images = {
        TB_IMG: picture(),
        JD_IMG: picture(),
        AM_IMG: picture(),
        TB_ART: picture("#fcb45d"),
        JD_ART: picture("#a6d1d1"),
        AM_ART: picture("#ffdda3", 200),
    }
    requests = []

    def handle(request):
        url = str(request.url)
        assert request.method == "GET" and "cookie" not in request.headers
        assert "authorization" not in request.headers and "secret" not in url
        requests.append(url)
        if request.url.path == "/robots.txt":
            return httpx.Response(
                200, text="User-agent: *\nAllow: /\n", headers={"Set-Cookie": "ignore=secret"}
            )
        if url == CSS:
            return httpx.Response(200, text=f".ssd-module {{background-image:url('{JD_ART}')}}")
        if url in PAGES:
            if url == TB:
                return httpx.Response(
                    200,
                    content=PAGES[url].encode("gbk"),
                    headers={"content-type": "text/html; charset=gbk"},
                )
            return httpx.Response(200, text=PAGES[url])
        assert url in images
        return httpx.Response(200, content=images[url])

    monkeypatch.setattr(
        collect_products,
        "PublicCatalog",
        lambda: PublicCatalog(httpx.MockTransport(handle), lambda _: None),
    )
    urls = tmp_path / "urls.txt"
    urls.write_text(f"# 三个来源\n{JD}\n{AM}\n{TB}&tracking=secret\n{AM}?secret=true\n")
    db = tmp_path / "data"
    report = tmp_path / "products.jsonl"
    args = ["--urls-file", str(urls), "--data-dir", str(db)]
    assert collect_products.main([*args, "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["totals"] == {"subject": 1, "design": 3} and not db.exists()
    assert requests.count(AM) == 1
    assert collect_products.main([*args, "--approved", "--report", str(report)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["files"] == 6 and result["duplicate"] == 2
    assert result["subject"] == 1 and result["design"] == 3
    assert all(p["main"] == p["detail"] == 1 and not p["notice"] for p in result["products"])
    events = [json.loads(s) for s in report.read_text().splitlines()]
    assert "secret" not in report.read_text()
    assert any(e.get("brand") == "Mint" and e["price"] == "25.99" for e in events)
    index = SQLiteVectorIndex(db)
    assert MarketQueue(index).status() == {"jobs": {"ready": 4}, "origins": 6}
    with index.connect() as conn:
        assert set(conn.execute("SELECT platform,listing_id FROM catalog_products")) == {
            ("taobao", "123456:765432"),
            ("jd", "987654"),
            ("amazon", "B012345678"),
        }
        assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] >= 4
    assert collect_products.main([*args, "--approved"]) == 0
    assert json.loads(capsys.readouterr().out)["duplicate"] == 6
    with TestClient(create_app(Settings(data=db), vision=LocalVision(None))) as client:
        response = client.post(
            "/api/chat",
            data={"message": "商品名是水杯，只查本地双库，先分析", "model_id": "local"},
            files={"image": ("query.jpg", images[TB_IMG], "image/jpeg")},
        )
        assert response.status_code == 200
        samples = response.json()["turns"][0]["run"]["report"]["samples"]
        assert {s["library"] for s in samples} == {"subject", "design"}
        assert not any(s["demo"] for s in samples)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(403), "http_403"),
        (httpx.Response(429), "http_429"),
        (httpx.Response(200, text="<title>Robot Check</title>"), "access_challenge"),
    ],
)
def test_host_stops_after_denial(response, reason):
    hits = []

    def handle(req):
        hits.append(req.url.path)
        return httpx.Response(404) if req.url.path == "/robots.txt" else response

    client = PublicCatalog(httpx.MockTransport(handle), lambda _: None)
    for _ in range(2):
        with pytest.raises(FileRejected, match=reason):
            client.page(AM)
    assert hits == ["/robots.txt", "/dp/B012345678"]
    client.close()


def test_robots_denial_redirects_and_detail_css_partial():
    hits = []

    def handle(req):
        hits.append(str(req.url))
        if req.url.path == "/robots.txt":
            if req.url.host in ("item.taobao.com", "sku-market-gw.jd.com"):
                return httpx.Response(
                    200, text="User-agent: Googlebot\nAllow: /\n\nUser-agent: *\nDisallow: /"
                )
            return httpx.Response(404)
        if str(req.url) == JD:
            return httpx.Response(200, text=PAGES[JD])
        return httpx.Response(302, headers={"location": "https://invalid.example/login"})

    client = PublicCatalog(httpx.MockTransport(handle), lambda _: None)
    with pytest.raises(FileRejected, match="robots_denied"):
        client.page(TB)
    with pytest.raises(FileRejected, match="redirect"):
        client.page(AM)
    jd = client.page(JD)
    assert jd.note == "detail_css_robots_denied" and jd.record("", 3, 6, True).main_images == [
        JD_IMG
    ]
    assert TB not in hits and CSS not in hits and not any("invalid.example" in u for u in hits)
    client.close()


def webarchive(path):
    def resource(url, mime, raw):
        return {"WebResourceURL": url, "WebResourceMIMEType": mime, "WebResourceData": raw}

    doc = {
        "WebMainResource": resource(TB, "text/html", PAGES[TB].encode()),
        "WebSubresources": [
            resource(TB_IMG + "_300x300.jpg", "image/jpeg", picture()),
            resource(TB_ART, "image/jpeg", picture("#fcb45d")),
        ],
    }
    path.write_bytes(plistlib.dumps(doc, fmt=plistlib.FMT_BINARY))


def mhtml(path):
    doc = EmailMessage()
    doc.make_related()
    for url, mime, data in [
        (JD, "text/html", PAGES[JD].encode()),
        (CSS, "text/css", f".ssd-module {{background-image:url('{JD_ART}')}}".encode()),
        (JD_IMG, "image/jpeg", picture()),
        (JD_ART, "image/jpeg", picture("#adddaa")),
    ]:
        part = EmailMessage()
        first, last = mime.split("/")
        part.set_content(data, maintype=first, subtype=last)
        part["Content-Location"] = url
        doc.attach(part)
    path.write_bytes(doc.as_bytes())


def test_archives_never_call_network_and_skip_malformed_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("归档不能回源"))
    a = tmp_path / "商家授权.webarchive"
    b = tmp_path / "detail.mhtml"
    c = tmp_path / "invalid.webarchive"
    webarchive(a)
    mhtml(b)
    c.write_bytes(b"bad")
    db = tmp_path / "data"
    assert (
        collect_products.main(
            [
                "--archive",
                str(c),
                "--archive",
                str(a),
                "--archive",
                str(b),
                "--data-dir",
                str(db),
                "--approved",
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["invalid_rows"] == 1 and result["reasons"] == {"invalid_archive": 1}
    assert result["totals"] == {"subject": 1, "design": 2}
    reader = ArchiveCatalog()
    reader.page(a)
    with pytest.raises(FileRejected, match="missing_archive_image"):
        reader.photo("taobao", "https://img.alicdn.com/i/not-saved.jpg")


def test_broken_photo_and_bad_link_do_not_cancel_design(tmp_path, monkeypatch, capsys):
    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if str(req.url) == TB:
            return httpx.Response(200, text=PAGES[TB])
        if str(req.url) == TB_IMG:
            return httpx.Response(200, content=b"bad")
        if str(req.url) == TB_ART:
            return httpx.Response(200, content=picture("#23acaf"))
        pytest.fail("未知主机或页面区域")

    monkeypatch.setattr(
        collect_products,
        "PublicCatalog",
        lambda: PublicCatalog(httpx.MockTransport(handler), lambda _: None),
    )
    status = collect_products.main(
        [
            "--url",
            "https://example.com/private?token=sensitive",
            "--url",
            TB,
            "--approved",
            "--data-dir",
            str(tmp_path),
        ]
    )
    output = capsys.readouterr().out
    assert status == 1 and "sensitive" not in output
    result = json.loads(output)
    assert result["totals"] == {"subject": 0, "design": 1}
    assert result["reasons"] == {"invalid_url": 1, "invalid_image": 1}


def test_bounded_access_and_broken_robots():
    def answer(req):
        if req.url.host == "item.taobao.com":
            return httpx.Response(200, text="User-agent: *\nCrawl-delay: 1000000")
        return httpx.Response(503)

    client = PublicCatalog(httpx.MockTransport(answer), lambda _: pytest.fail("不应长时间等待"))
    with pytest.raises(FileRejected, match="crawl_delay_too_long"):
        client.page(TB)
    with pytest.raises(FileRejected, match="robots_unavailable"):
        client.page(JD)
    client.close()
