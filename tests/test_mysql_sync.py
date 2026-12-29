"""不联网，真实 SQLite 队列与主体/设计编码。MySQL 仅提供元数据和图片字节。"""

from hashlib import sha256
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from PIL import Image, ImageDraw

from app.domain.catalog.catalog import FileRejected
from app.infrastructure.commerce.public_catalog import decode_photo
from app.infrastructure.embedding.visual_encoder import DESIGN, SUBJECT
from app.infrastructure.persistence import mysql_sync
from scripts.catalog_preview import checked_source, csv_cell
from scripts.expand_brands import records
from scripts.expand_jd import candidates
from scripts.import_products import catalog_session


def picture(bg, color, width=380, height=400):
    data = BytesIO()
    image = Image.new("RGB", (width, height), bg)
    ImageDraw.Draw(image).rounded_rectangle(
        (width // 4, 24, width * 3 // 4, height - 20), 17, fill=color
    )
    image.save(data, "PNG")
    return data.getvalue()


class LocalSource:
    def __init__(self, monkeypatch):
        self.links = []
        self.data = {}
        self.reads = []
        monkeypatch.setattr(mysql_sync, "associations", lambda db: self.links)
        monkeypatch.setattr(mysql_sync, "load_photo", self.load)

    def add(self, raw, role="main", pid="100123", sku=""):
        digest = sha256(raw).digest()
        self.data[digest] = raw
        self.links.append(
            {
                "platform": "jd",
                "product_id": pid,
                "sku_id": sku,
                "brand": "样品",
                "title": "绿色随行杯",
                "category": "随行杯",
                "source_url": f"https://item.jd.com/{pid}.html",
                "image_sha256": digest,
                "image_role": role,
                "image_url": f"https://img12.360buyimg.com/n1/{digest.hex()}.png",
            }
        )

    def load(self, db, digest):
        self.reads.append(digest)
        if digest not in self.data:
            raise FileRejected("corrupt_or_missing_blob")
        return decode_photo(self.data[digest])


def test_snack_pair_visible_to_semantic_retrieval(tmp_path, monkeypatch):
    from app.application.retrieval.semantic_search import LABELS
    from app.domain.retrieval.references import category_for

    src = LocalSource(monkeypatch)
    for role, color in (("main", "peru"), ("detail", "orange")):
        src.add(picture("white", color), role)
        src.links[-1].update(platform="pdd", title="香辣薯片", category="小零食")
    assert category_for("香辣薯片") == "小零食" and "小零食" in LABELS
    with catalog_session(tmp_path, False, None, None) as (importer, index, _):
        assert mysql_sync.sync(None, importer, index)["results"] == {"subject": 1, "design": 1}
        assert mysql_sync.sync(None, importer, index)["processed"] == 0
        with index.connect() as db:
            assert db.execute("SELECT DISTINCT product_id, category FROM media").fetchall() == [
                ("pdd:100123", "小零食")
            ]


def test_sync_is_incremental_preserves_shared_origins_and_recovers_removal(tmp_path, monkeypatch):
    src = LocalSource(monkeypatch)
    first = picture("white", "teal")
    src.add(first)
    src.add(first, sku="alt")
    src.add(picture("peachpuff", "green"), "detail")
    with catalog_session(tmp_path, False, None, None) as (importer, index, _):
        partial = mysql_sync.sync(None, importer, index, limit=1)
        assert partial["remaining"] == 2 and partial["results"] == {"subject": 1}
        again = mysql_sync.sync(None, importer, index)
        assert again["skipped"] == 1 and again["results"] == {"duplicate": 1, "design": 1}
        assert again["totals"] == {"subject": 1, "design": 1}
        assert importer.queue.status()["origins"] == 3
        assert mysql_sync.sync(None, importer, index)["processed"] == 0
        assert len(src.reads) == 3
        src.add(picture("orchid", "navy"), "detail")  # 同一商品后补详情
        assert mysql_sync.sync(None, importer, index)["results"] == {"design": 1}
        with index.connect() as conn:
            assert set(conn.execute("SELECT space,encoder FROM embeddings")) == {
                ("subject", SUBJECT),
                ("design", DESIGN),
            }
            asset = conn.execute("SELECT id FROM media WHERE space='subject'").fetchone()[0]
        index.remove("subject", asset)
        resumed = mysql_sync.sync(None, importer, index)
        assert resumed["processed"] == 2
        assert resumed["totals"] == {"subject": 1, "design": 2}


def test_unreadable_blob_retried_blank_and_main_copy_not_indexed_as_design(tmp_path, monkeypatch):
    src = LocalSource(monkeypatch)
    raw = picture("white", "teal")
    src.add(raw)
    src.add(raw, "detail")
    src.add(picture("white", "white"), "detail")
    src.add(picture("green", "orange"), "detail")
    missing = src.links[-1]["image_sha256"]
    pending = src.data.pop(missing)
    with catalog_session(tmp_path, False, None, None) as (importer, index, _):
        run = mysql_sync.sync(None, importer, index)
        assert run["totals"] == {"subject": 1, "design": 0}
        assert run["reasons"] == {"low_quality": 1, "same_as_main": 1, "corrupt_or_missing_blob": 1}
        src.data[missing] = pending
        assert mysql_sync.sync(None, importer, index)["results"] == {"design": 1}
        assert mysql_sync.sync(None, importer, index)["processed"] == 0


def test_failed_long_image_does_not_checkpoint_unfinished_segments(tmp_path, monkeypatch):
    src = LocalSource(monkeypatch)
    src.add(picture("yellow", "blue", 320, 1700), "detail")
    with catalog_session(tmp_path, False, None, None) as (importer, index, _):
        original = importer.store_image

        def fail_last(product, name, role, segment, image):
            if segment == 2:
                raise RuntimeError("injected")
            return original(product, name, role, segment, image)

        monkeypatch.setattr(importer, "store_image", fail_last)
        assert mysql_sync.sync(None, importer, index)["results"]["failed"] == 1
        assert not mysql_sync.completed(index)
        monkeypatch.setattr(importer, "store_image", original)
        assert mysql_sync.sync(None, importer, index)["processed"] == 1
        assert mysql_sync.sync(None, importer, index)["skipped"] == 1


def test_load_photo_checks_bytes():
    db = MagicMock()
    cur = db.cursor.return_value.__enter__.return_value
    data = picture("tan", "teal")
    cur.fetchone.return_value = {"content": data}
    with pytest.raises(FileRejected):
        mysql_sync.load_photo(db, bytes(32))
    with mysql_sync.load_photo(db, sha256(data).digest()) as img:
        assert img.size == (380, 400)


def test_candidate_domains_and_brand_gallery_boundaries(tmp_path):
    source = tmp_path / "list.json"
    source.write_text('{"鼠标":["abcde","abcde","fghjk"],"键盘":["klmno"]}', encoding="utf-8")
    assert [kind for kind, _ in candidates([source])] == ["鼠标", "键盘", "鼠标"]
    source.write_text('{"鼠标":["https://invalid/"]}', encoding="utf-8")
    with pytest.raises(ValueError):
        list(candidates([source]))
    root = "https://cdn.shopify.com/s/files/1/photos/"
    samples = [
        {
            "id": 123456,
            "title": "Travel Mug",
            "handle": "travel-mug",
            "images": [{"src": root + "main.png"}, {"src": root + "gallery.png"}],
            "body_html": f'<img src="{root}details.jpg"><img src="https://evil.test/t.jpg">',
        }
    ]
    ((p, _),) = records(samples, "Stanley", "随行杯")
    assert p.main_images == [root + "main.png?width=600"]
    assert p.detail_images == [root + "details.jpg?width=600"]
    row = {**p.model_dump(), "source_url": p.source}
    assert checked_source(row).url == p.source
    row["source_url"] = "https://www.stanley1913.com.evil.test/products/travel-mug"
    with pytest.raises(FileRejected):
        checked_source(row)
    assert csv_cell(" +SUM(A1:A2)").startswith("'")
