"""本地队列与向量库的组合测试，全部图片由测试生成。"""

import io
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.application.retrieval.library import VisualLibrary
from app.application.retrieval.research import Candidates
from app.application.usecases.ingestion import MarketIngestion, candidate
from app.domain.design.models import StudioError
from app.domain.retrieval.references import PlatformReport, Product
from app.infrastructure.commerce.market_queue import MarketQueue
from app.infrastructure.config import Settings
from app.infrastructure.embedding.visual_encoder import DESIGN, VisualEncoder
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.local import LocalVision


def sample(color="#306698", bg="white"):
    pic = Image.new("RGB", (480, 480), bg)
    ImageDraw.Draw(pic).rounded_rectangle((103, 44, 321, 403), radius=34, fill=color)
    return pic


JD = Product(
    "京东",
    "蓝色随行杯",
    "https://item.jd.com/98765.html",
    "",
    ("front",),
    ("poster",),
    platform="jd",
    listing_id="98765",
)
TB = Product(
    "淘宝",
    "随行杯",
    "https://item.taobao.com/item.htm?id=98765",
    "",
    ("other",),
    ("other-poster",),
    platform="taobao",
    listing_id="98765",
)


@pytest.fixture
def pipeline(tmp_path):
    index = SQLiteVectorIndex(tmp_path)
    lib = VisualLibrary(index, VisualEncoder())
    return MarketIngestion(MarketQueue(index), lib, LocalVision(None), {"jd", "taobao"})


def collect(pipeline, rows, photos):
    reports = [
        PlatformReport(platform=name, status="ready")
        for name in dict.fromkeys(p.store for p, _, _ in rows)
    ]
    batch = Candidates("随行杯", gallery=rows, reports=reports, market=True)
    pipeline.collect(batch, photos, None)
    return [r.ingestion for r in reports]


def test_cross_platform_resize_and_recompression_do_not_create_new_vectors(pipeline):
    p = sample()
    buf = io.BytesIO()
    p.resize((400, 400)).save(buf, "JPEG", quality=84)
    similar = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    assert p.size != similar.size
    original, other = collect(
        pipeline, [(JD, "front", "主图"), (TB, "other", "主图")], {"front": p, "other": similar}
    )
    assert original.subject == 1 and other.duplicate == 1
    assert pipeline.queue.status() == {"jobs": {"ready": 1}, "origins": 2}
    assert {s["platform"] for s in pipeline.queue.recent()} == {"taobao", "jd"}
    red = sample("#dd3344")
    assert collect(pipeline, [(TB, "other", "主图")], {"other": red})[0].subject == 1
    assert pipeline.library.index.counts() == {"subject": 2, "design": 0}
    with pipeline.library.index.connect() as db:
        assert {r[0] for r in db.execute("SELECT product_id FROM media")} == {
            "taobao:98765",
            "jd:98765",
        }


def test_bad_quality_missing_photo_and_wrong_category_do_not_publish(pipeline):
    for pic in (
        Image.new("RGB", (500, 500), "#ff0000"),
        sample().resize((80, 80)),
        sample("#fdfdfd"),
        sample().resize((100, 640)),
    ):
        assert candidate(JD, "front", "主图", pic, "随行杯") is None
    assert candidate(JD, "poster", "主图", sample(), "随行杯") is None
    assert candidate(JD, "front", "主图", sample(), "耳机") is None
    assert candidate(replace(JD, platform=None), "front", "主图", sample(), "随行杯") is None
    stats = collect(
        pipeline,
        [(JD, "front", "主图"), (JD, "poster", "详情图")],
        {"front": Image.new("RGB", (380, 380))},
    )[0]
    assert stats.filtered == stats.failed == 1
    assert not pipeline.library.index.path.exists()
    stats = collect(
        pipeline,
        [(JD, "front", "主图"), (JD, "poster", "详情图")],
        {"front": sample(), "poster": sample()},
    )[0]
    assert stats.duplicate == stats.subject == 1
    assert pipeline.library.index.counts() == {"subject": 1, "design": 0}


def test_invalid_mask_rejected_without_discarding_design(pipeline):
    class BadMask:
        def analyze(self, *args):
            raise StudioError("private details")

    pipeline.vision = BadMask()
    stats = collect(
        pipeline,
        [(JD, "front", "主图"), (JD, "poster", "详情图")],
        {"front": sample(), "poster": sample(bg="#ffbb77")},
    )[0]
    assert stats.filtered == stats.design == 1
    assert pipeline.queue.status()["jobs"] == {"rejected": 1, "ready": 1}
    assert pipeline.queue.recover() == []
    with pipeline.library.index.connect() as db:
        assert db.execute("SELECT count(png) FROM market_media").fetchone() == (0,)
    assert pipeline.library.index.counts() == {"subject": 0, "design": 1}


def test_failed_job_is_retried_from_persisted_pixels_and_can_be_removed(pipeline, tmp_path, caplog):
    class Fault:
        def embed(self, *args):
            raise RuntimeError("credential-from-provider")

    pipeline.library.encoder = Fault()
    rows = [(JD, "poster", "详情图")]
    for _ in range(4):
        assert collect(pipeline, rows, {"poster": sample()})[0].failed == 1
    assert "credential-from-provider" not in caplog.text
    index = SQLiteVectorIndex(tmp_path)
    queue = MarketQueue(index)
    assert queue.recent()[0]["attempts"] == 3
    assert queue.status()["jobs"] == {"failed": 1}
    assert index.counts() == {"subject": 0, "design": 0}
    new = MarketIngestion(queue, VisualLibrary(index, VisualEncoder()), LocalVision(None), {"jd"})
    [ident] = queue.recover()
    assert new.process(ident) == "design"
    assert queue.recent()[0]["reason"] is None
    assert new.library.search("design", sample(), "随行杯", 1)[0].asset.asset_id == ident
    index.remove("design", ident)
    assert queue.status() == {"jobs": {}, "origins": 0}
    assert not new.library.search("design", sample(), "随行杯", 1)


def test_atomic_publish_lease_and_withdrawal(pipeline):
    item = candidate(JD, "poster", "详情图", sample(), "随行杯")
    queue = pipeline.queue
    ident, _ = queue.stage(item)
    with ThreadPoolExecutor(max_workers=4) as pool:
        claims = list(pool.map(queue.claim, [ident] * 4))
    [first] = [w for w in claims if w]
    assert queue.stage(item) == (ident, "pending")
    assert queue.recover() == []
    with sqlite3.connect(queue.index.path) as db:
        db.execute("UPDATE market_media SET lease_until=0")
    second = queue.claim(ident)
    vec, jpeg = pipeline.library.prepare(item.asset, sample(), pipeline.vision)
    assert not queue.publish(first, vec, jpeg)
    with pytest.raises(StudioError):
        queue.publish(second, {DESIGN: np.ones(3)}, jpeg)
    assert queue.status()["jobs"] == {"running": 1}
    assert queue.index.counts()["design"] == 0
    queue.index.remove("design", ident)
    assert not queue.publish(second, vec, jpeg)
    assert queue.index.counts()["design"] == 0


def test_honors_platform_settings(monkeypatch):
    monkeypatch.setenv("STUDIO_GLOBEX_CHAT", "0")
    monkeypatch.setenv("STUDIO_GLOBEX_GLM_IMAGE", "0")
    monkeypatch.setenv("STUDIO_MARKET_INGEST", "jd, Amazon ,jd")
    assert Settings.load().market_ingest == ("jd", "amazon")
    monkeypatch.setenv("STUDIO_MARKET_INGEST", "unexpected")
    with pytest.raises(StudioError):
        Settings.load()
