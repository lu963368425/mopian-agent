"""离线测试商品原图采集、事务及 MySQL 导出，不连接用户的数据库。"""

from hashlib import sha256
from io import BytesIO
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image

from app.domain.catalog.catalog import FileRejected, ProductRecord
from app.domain.catalog.discovery import Offer
from app.infrastructure.commerce.category_search import CategorySearch
from app.infrastructure.commerce.local_catalog import read_catalog, read_photo
from app.infrastructure.persistence.mysql_catalog import fetch_photos, photo, read_image, save
from scripts import catalog_preview
from scripts.mysql_catalog import collect

URL = "https://www.amazon.com/dp/B012345678"
MAIN = "https://m.media-amazon.com/images/I/main.jpg"


def image_bytes():
    raw = BytesIO()
    Image.new("RGB", (250, 300), "green").save(raw, "JPEG")
    return raw.getvalue()


def product():
    return ProductRecord(
        platform="amazon",
        product_id="B012345678",
        title="Travel mug <script>⚡</script>",
        category="随行杯",
        source=URL,
        approved=False,
        main_images=[MAIN],
    )


def test_online_only_keeps_source_price_original_and_skips_bad_image(tmp_path, monkeypatch):
    data = image_bytes()

    def handle(req):
        assert not req.content and "cookie" not in req.headers
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if req.url.path == "/s":
            return httpx.Response(200, text='<a href="/dp/B012345678?ref=track">cup</a>')
        if str(req.url) == URL:
            return httpx.Response(
                200,
                text=f"""
                <h1 id="productTitle">Travel mug</h1>
                <meta property="product:price:amount" content="10.99">
                <meta property="product:price:currency" content="USD">
                <img id="landingImage" src="{MAIN}">
                <div id="aplus"><img src="{MAIN.replace("main", "bad")}"></div>
            """,
            )
        if str(req.url) == MAIN:
            return httpx.Response(200, content=data)
        assert str(req.url) == MAIN.replace("main", "bad")
        return httpx.Response(200, content=b"html")

    stored = []
    monkeypatch.setattr("scripts.mysql_catalog.save", lambda db, o, p: stored.append((o, p)))
    reader = CategorySearch(tmp_path, transport=httpx.MockTransport(handle), pause=lambda _: None)
    monkeypatch.setattr(reader, "_archives", lambda *_: pytest.fail("不读取本机归档"))
    try:
        assert collect(None, reader, ["随行杯"], ["amazon"]) == 1
    finally:
        reader.close()
    offer, images = stored[0]
    assert (offer.product.source, offer.price, offer.currency) == (URL, "10.99", "USD")
    assert len(offer.product.detail_images) == 1
    assert images == [photo("main", 1, MAIN, data)]
    assert images[0].digest == sha256(data).digest()
    assert images[0].content == data


def test_exact_duplicates_collapse_but_roles_remain_distinct():
    reader = MagicMock()
    reader.photo_bytes.return_value = image_bytes()
    p = product().model_copy(update={"main_images": [MAIN, MAIN], "detail_images": [MAIN]})
    photos, errors = fetch_photos(p, reader)
    assert not errors and [row.role for row in photos] == ["main", "detail"]
    assert photos[0].digest == photos[1].digest


def test_new_only_skips_both_known_url_and_identity_before_collecting(tmp_path, monkeypatch):
    db = MagicMock()
    cur = db.cursor.return_value.__enter__.return_value
    cur.__iter__.return_value = [
        {"platform": "amazon", "product_id": "B012345678", "sku_id": "", "source_url": URL},
        {"platform": "amazon", "product_id": "B012345679", "sku_id": "", "source_url": "old"},
    ]
    requested = []

    def handle(req):
        path = req.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if path == "/s":
            assert req.url.params["k"] == "joggers"
            results = "".join(f'<a href="/dp/B0{i}">Link</a>' for i in range(12345678, 12345684))
            return httpx.Response(200, text=results)
        requested.append(path)
        if str(req.url) == MAIN:
            return httpx.Response(200, content=image_bytes())
        return httpx.Response(
            200,
            text=f'<h1 id="productTitle">Cotton Joggers</h1><img id="landingImage" src="{MAIN}">',
        )

    saved = []
    monkeypatch.setattr("scripts.mysql_catalog.save", lambda db, o, p: saved.append(o.product.key))
    reader = CategorySearch(tmp_path, transport=httpx.MockTransport(handle), pause=lambda _: None)
    try:
        assert collect(db, reader, ["运动裤"], ["amazon"], limit=3, new_only=True) == 3
    finally:
        reader.close()
    assert "/dp/B012345678" not in requested
    assert "/dp/B012345679" in requested
    assert saved == ["amazon:B012345680", "amazon:B012345681", "amazon:B012345682"]
    assert requested.count("/images/I/main.jpg") == 3
    assert "/dp/B012345683" not in requested


def test_product_transaction_rolls_back_if_association_fails():
    db = MagicMock()
    cur = db.cursor.return_value.__enter__.return_value
    cur.lastrowid = 12
    cur.execute.side_effect = [1, 1, RuntimeError("constraint")]
    offer = Offer(product(), "description", MagicMock(), "公开搜索")
    with pytest.raises(ValueError):
        save(db, offer, [])
    db.begin.assert_not_called()
    with pytest.raises(RuntimeError):
        save(db, offer, [photo("main", 1, MAIN, image_bytes())])
    assert cur.execute.call_args.args[1][0] == 12
    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_readback_rejects_wrong_digest():
    db = MagicMock()
    cur = db.cursor.return_value.__enter__.return_value
    cur.fetchone.return_value = {"content": image_bytes()}
    with pytest.raises(FileRejected, match="image_mismatch"):
        read_image(db, bytes(32))


def test_export_local_images_escapes_html_and_keeps_review_gate(tmp_path, monkeypatch):
    content = image_bytes()
    p = product().model_dump()
    p.update(source_url=URL, price_text="", currency="")
    link = {
        "image_role": "main",
        "sha256": sha256(content).digest(),
        "mime_type": "image/jpeg",
        "width": 250,
        "height": 300,
    }
    monkeypatch.setattr(catalog_preview, "entries", lambda _: [(p, [link])])
    monkeypatch.setattr(catalog_preview, "read_image", lambda *_: content)
    folder = tmp_path / "snapshot"
    catalog_preview.export(None, folder)
    with pytest.raises(FileExistsError):
        catalog_preview.export(None, folder)
    html = (folder / "index.html").read_text("utf-8")
    assert "<script>" not in html and "&lt;script&gt;" in html and MAIN not in html
    ((_, row, error),) = read_catalog(folder / "products.jsonl")
    assert not error and not row.approved and row.key == product().key
    assert read_photo(folder, row.main_images[0]).size == (250, 300)


def test_pdd_export_links_only_to_matching_public_listing():
    url = "https://mobile.yangkeduo.com/poros/h5?goods_id=123456&sku_id=654321&region=SG"
    p = {"platform": "pdd", "product_id": "123456", "sku_id": "654321", "source_url": url}
    assert catalog_preview.checked_source(p).url == url
    for bad in [
        url + "&ad_cks=test",
        url.replace("123456", "987654"),
        url.replace("654321", "765432"),
        url.replace(".com/", ".com.example/"),
    ]:
        with pytest.raises(FileRejected, match="invalid_pdd_url"):
            catalog_preview.checked_source({**p, "source_url": bad})


def test_pdd_guide_listing_must_match_sign_without_sku():
    sign = "E9X2bcj-i-JGNlERwfDBdyzgCjmFn2y3_Jb4JPmRgx"
    url = f"https://www.miaogou.net/pdditem/s/{sign}.html"
    p = {"platform": "pdd", "product_id": sign, "sku_id": "", "source_url": url}
    assert catalog_preview.checked_source(p).url == url
    for change in [
        {"sku_id": "123"},
        {"product_id": sign.lower()},
        {"source_url": url + "?redirect=test"},
        {"source_url": url.replace(".net/", ".net.example/")},
    ]:
        with pytest.raises(FileRejected, match="invalid_pdd_url"):
            catalog_preview.checked_source({**p, **change})
