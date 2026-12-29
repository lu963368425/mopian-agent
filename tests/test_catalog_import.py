"""离线商品批次与主 Agent 的隔离集成测试，仅使用临时目录。"""

import json
import socket

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.usecases.ingestion import candidate
from app.domain.retrieval.references import Product
from app.infrastructure.commerce.market_queue import MarketQueue
from app.infrastructure.config import Settings
from app.infrastructure.embedding.visual_encoder import DESIGN, SUBJECT, VisualEncoder
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app
from scripts.import_products import import_catalog, main


def cup(bg="white", x=114, color="#238780"):
    image = Image.new("RGB", (400, 400), bg)
    ImageDraw.Draw(image).rounded_rectangle((x, 54, x + 165, 346), 25, fill=color)
    return image


ROW = {
    "platform": "jd",
    "product_id": "2026",
    "sku_id": "mint",
    "title": "薄荷绿水杯",
    "category": "水杯",
    "brand": "自有品牌",
    "source": "商家素材",
    "license": "已授权",
    "approved": True,
    "main_images": ["主图.png"],
    "detail_images": ["海报.jpg"],
}


@pytest.fixture
def batch(tmp_path):
    root = tmp_path / "商品 清单"
    root.mkdir()
    cup().save(root / "主图.png")
    cup("#ffd19e", 185).save(root / "海报.jpg")
    manifest = root / "products.json"
    manifest.write_text(json.dumps([ROW]), encoding="utf-8")
    return manifest, tmp_path / "data"


def test_batch_replay_sources_and_vectors(batch):
    manifest, data = batch
    cup().resize((320, 320)).save(manifest.parent / "小图.jpg", quality=92)
    rows = [
        {**ROW, "detail_images": ["小图.jpg", "海报.jpg"]},
        {**ROW, "platform": "taobao", "main_images": ["小图.jpg"]},
        {**ROW, "sku_id": "green"},
    ]
    manifest.write_text(json.dumps(rows))
    result = import_catalog(manifest, data)
    assert result["rows"] == 3 and result["files"] == 7
    assert result["totals"] == {"subject": 1, "design": 1}
    assert result["subject"] == result["design"] == 1 and result["duplicate"] == 5
    index = SQLiteVectorIndex(data)
    before = index.path.read_bytes()
    preview = import_catalog(manifest, data, dry_run=True)
    assert preview["duplicate"] == 7 and index.path.read_bytes() == before
    replay = import_catalog(manifest, data)
    assert replay == {**preview, "dry_run": False}
    assert MarketQueue(index).status() == {"jobs": {"ready": 2}, "origins": 6}
    with index.connect() as db:
        assert db.execute("SELECT sum(attempts) FROM market_media").fetchone() == (2,)
        assert db.execute(
            "SELECT product_id,sku_id,category,brand,source,license FROM catalog_products "
            "WHERE platform='jd' AND listing_id='2026:mint'"
        ).fetchone() == ("2026", "mint", "随行杯", "自有品牌", "商家素材", "已授权")
        assert db.execute(
            "SELECT count(*) FROM market_origins JOIN catalog_products USING(platform,listing_id)"
        ).fetchone() == (6,)
        vectors = dict(db.execute("SELECT encoder,vector FROM embeddings"))
        assert set(vectors) == {SUBJECT, DESIGN}
        for vector in vectors.values():
            assert np.linalg.norm(np.frombuffer(vector, dtype="<f4")) == pytest.approx(1)
        assets = db.execute("SELECT space,id FROM media").fetchall()
    for space, ident in assets:
        index.remove(space, ident)
    with index.connect() as db:
        assert not db.execute("SELECT * FROM catalog_products").fetchall()


def test_cli_csv_dry_run_and_report_without_network(batch, monkeypatch, capsys):
    manifest, data = batch
    csv_path = manifest.with_suffix(".csv")
    csv_path.write_text(
        "platform,product_id,sku_id,title,category,approved,main_images,detail_images\n"
        'amazon,ASIN01,,"春季,水杯",水杯,1,主图.png,海报.jpg|主图.png\n'
        "jd,100,,水杯,水杯,0,未审核.png,\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setenv("STUDIO_DATA_DIR", str(data))
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("不应联网"))
    report = manifest.with_name("report.jsonl")
    args = [str(csv_path), "--dry-run", "--report", str(report)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] and result["unapproved_rows"] == 1
    assert result["files"] == 3 and result["duplicate"] == 1
    assert result["totals"] == {"subject": 1, "design": 1}
    assert not data.exists()
    content = report.read_text()
    events = [json.loads(line) for line in content.splitlines()]
    assert [e["status"] for e in events] == ["subject", "design", "duplicate", "unapproved_rows"]
    assert events[2]["index"] == 2 and events[2]["row"] == 2
    assert ".png" not in content and str(data) not in content
    assert main(args) == 2 and report.read_text() == content
    assert not data.exists()


def test_jsonl_isolates_bad_rows_and_rejects_unsafe_files(batch, capsys):
    manifest, data = batch
    catalog = manifest.with_suffix(".jsonl")
    root = catalog.parent
    cup().save(root.parent / "outside.png")
    (root / "escape.png").symlink_to(root.parent / "outside.png")
    (root / "bad.png").write_bytes(b"not an image")
    cup().resize((159, 200)).save(root / "small.png")
    Image.new("RGB", (240, 240), "white").save(root / "blank.png")
    names = [
        "https://example.com/secret",
        "../outside.png",
        str(root / "主图.png"),
        "escape.png",
        "missing.png",
        "bad.png",
        "small.png",
        "blank.png",
        "主图.png",
    ]
    rows = [
        {**ROW, "approved": "true"},
        {**ROW, "category": "背包"},
        {**ROW, "private": "sensitive"},
        {**ROW, "main_images": [], "detail_images": []},
        {**ROW, "main_images": names},
    ]
    catalog.write_text("{bad json\n\n" + "\n".join(map(json.dumps, rows)))
    assert main([str(catalog), "--data-dir", str(data)]) == 1
    content = capsys.readouterr().out
    result = json.loads(content)
    assert result["rows"] == 6 and result["invalid_rows"] == 5
    assert result["failed"] == 5 and result["filtered"] == 3
    assert result["reasons"]["unsafe_path"] == 4
    assert result["reasons"]["category_mismatch"] == 1
    assert result["reasons"]["invalid_image"] == 2
    assert result["totals"] == {"subject": 1, "design": 1}
    assert "secret" not in content and "sensitive" not in content and str(root) not in content


def test_long_detail_panels_and_transparent_subject(batch):
    manifest, data = batch
    root = manifest.parent
    black = Image.new("RGBA", (320, 320), (0, 0, 0, 0))
    ImageDraw.Draw(black).ellipse((40, 40, 280, 280), fill="black")
    black.save(root / "black.png")
    strip = Image.new("RGB", (240, 1440), "white")
    draw = ImageDraw.Draw(strip)
    draw.rectangle((30, 100, 156, 609), fill="#238780")
    draw.rectangle((70, 780, 190, 1340), fill="#af3140")
    strip.save(root / "long.webp", lossless=True)
    row = {**ROW, "main_images": ["black.png", "long.webp"], "detail_images": ["long.webp"]}
    manifest.write_text(json.dumps([row]))
    report = root / "segments.jsonl"
    result = import_catalog(manifest, data, report_file=report)
    assert result["files"] == 3 and result["filtered"] == 1
    assert result["totals"] == {"subject": 1, "design": 2}
    events = [json.loads(line) for line in report.read_text().splitlines()]
    assert [e["segment"] for e in events if e["status"] == "design"] == [1, 2]


def test_failed_embeddings_can_resume_without_repeating_successes(batch, monkeypatch):
    manifest, data = batch
    original = VisualEncoder.embed

    def fail_design(self, space, *args):
        if space == "design":
            raise ValueError("unavailable")
        return original(self, space, *args)

    with monkeypatch.context() as patch:
        patch.setattr(VisualEncoder, "embed", fail_design)
        result = import_catalog(manifest, data)
    assert result["reasons"] == {"encoding_failed": 1}
    assert result["totals"] == {"subject": 1, "design": 0}
    replay = import_catalog(manifest, data)
    assert replay["duplicate"] == 1 and replay["design"] == 1
    assert replay["totals"] == {"subject": 1, "design": 1}


def test_already_running_local_chat_can_query_both_spaces(batch):
    manifest, data = batch
    with TestClient(create_app(Settings(data=data), vision=LocalVision(None))) as api:
        assert import_catalog(manifest, data)["failed"] == 0
        response = api.post(
            "/api/chat",
            data={"message": "商品名是水杯，只查本地双库，先分析", "model_id": "local"},
            files={"image": ("cup.png", (manifest.parent / "主图.png").read_bytes(), "image/png")},
        )
        assert response.status_code == 200, response.text
        turn = response.json()["turns"][0]
        samples = turn["run"]["report"]["samples"]
        assert not turn["job"]
        assert {s["library"] for s in samples} == {"subject", "design"}
        assert all(not s["demo"] and not s["url"] and s["similarity"] > 0 for s in samples)
        assert "商家素材" not in response.text and "主图.png" not in response.text


def test_offline_rows_share_fingerprints_with_platform_queue(batch):
    manifest, data = batch
    index = SQLiteVectorIndex(data)
    queue = MarketQueue(index)
    listing = Product("淘宝", "水杯", "", "", ("url",), platform="taobao", listing_id="2026")
    ident, state = queue.stage(candidate(listing, "url", "主图", cup(), "随行杯"))
    assert state == "queued"
    # 已排队但中断的素材在本地清单再次命中，可继续完成编码。
    result = import_catalog(manifest, data)
    assert result["subject"] == result["design"] == 1
    assert queue.stage(candidate(listing, "url", "主图", cup(), "随行杯")) == (ident, "duplicate")
    assert queue.status() == {"jobs": {"ready": 2}, "origins": 3}
    # 另一批只提交详情时也排除同款主图。
    manifest.write_text(json.dumps([{**ROW, "main_images": [], "detail_images": ["主图.png"]}]))
    assert import_catalog(manifest, data)["duplicate"] == 1
    assert index.counts() == {"subject": 1, "design": 1}


@pytest.mark.parametrize(
    ("suffix", "body", "status"),
    [
        (".csv", "title,title\n", 2),
        (".json", "{}", 2),
        (".txt", "[]", 2),
        (".jsonl", "\n", 1),
        (".json", json.dumps([{**ROW, "approved": False}]), 1),
    ],
)
def test_unusable_manifest_does_not_create_a_library(batch, suffix, body, status):
    manifest, data = batch
    file = manifest.with_suffix(suffix)
    file.write_text(body)
    assert main([str(file), "--data-dir", str(data)]) == status
    assert not data.exists()
