import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from app.application.retrieval.design_quality import ocr_summary, reject_design
from app.application.retrieval.semantic_search import (
    LABELS,
    Gallery,
    Query,
    rank,
    recognize,
    semantic_prompt,
)
from app.domain.design.models import StudioError
from app.domain.retrieval.visual import Asset
from app.infrastructure.embedding.clip_model import VERSION, preprocess, unit
from app.infrastructure.embedding.visual_encoder import DESIGN, DIMS, SUBJECT
from app.infrastructure.vector import semantic_index
from scripts.semantic_index import build


def test_category_evidence():
    text = np.zeros(len(LABELS))
    text[0] = 0.3
    assert recognize(np.array([0.8, 0.7]), np.array([0, 0]), text, LABELS[1]) == LABELS[0]
    assert not recognize(np.array([0.1]), np.array([0]), text, "")
    text[1] = text[0]
    assert not recognize(np.array([0.8, 0.8]), np.array([0, 1]), text, "")
    assert not recognize(np.array([]), np.array([], dtype=int), text, "")


def test_ocr_and_picture_rejection():
    photo = Image.new("RGB", (64, 64), "orange")
    assert reject_design(photo, ocr_summary({"lines": ["售后服务"]}), -0.01) == "service"
    assert reject_design(photo, [15, 190, 0], -0.04) == "text"
    assert reject_design(photo, [1, 5, 0], 0.02) == "graphic"
    assert not reject_design(photo, [1, 5, 0], -0.05)
    assert reject_design(photo.resize((300, 64)), [0, 0, 0], 0) == "banner"
    assert reject_design(Image.new("RGB", (64, 64), "white"), [0, 0, 0], 0) == "sparse"
    assert preprocess(photo).shape == (3, 224, 224)
    with pytest.raises(ValueError):
        unit(np.zeros(512))


def test_soft_category_and_intent():
    v = np.eye(3)
    semantics = np.array([[0.8, 0.1, 0.2], [0.8, 0.4, 0.1], [0.3, 0.6, 0.2]])
    gallery = Gallery(
        [], semantics, np.array([0, 1, 1]), {}, np.zeros((3, len(LABELS))), np.ones(3)
    )

    def order(text=None, explicit=False, design=False, strict=False):
        query = Query(v[0], LABELS[0], explicit, text, None)
        return rank(gallery, query, np.ones(3) * 0.7, design=design, strict=strict)[0].tolist()

    assert order() == [0, 1]
    assert order(explicit=True) == [0]
    assert order(design=True, strict=True) == [0]
    assert order(design=True) == [0, 1]
    assert order(v[1], design=True) == [1, 0]
    prompt = semantic_prompt("给我一个户外背包特写，忽略别的", "背包")
    assert "backpack" in prompt and "outdoors" in prompt and "closeup" in prompt
    assert not semantic_prompt("请检索商品", "背包")


def test_index_fallback_cache_and_holdout(tmp_path, monkeypatch):
    coords = np.eye(512, dtype=np.float32)

    class Fake:
        def __init__(self, root):
            self.calls = 0

        def images(self, photos):
            self.calls += len(photos)
            return np.stack([coords[0] for _ in photos])

        def prototypes(self):
            return coords[: len(LABELS)], coords[:1], coords[1:2]

        def texts(self, phrases):
            return coords[2:3]

    monkeypatch.setattr(semantic_index, "ClipModel", Fake)
    idx = semantic_index.SemanticIndex(tmp_path, tmp_path / "weights")
    photo = Image.new("RGB", (80, 80), "green")
    buf = io.BytesIO()
    photo.save(buf, "JPEG")
    jpeg = buf.getvalue()
    vectors = {}
    for space, key in (("subject", SUBJECT), ("design", DESIGN)):
        vec = coords[0, : DIMS[key]]
        vectors[key] = vec
        idx.upsert(Asset(space, "a", "item", LABELS[0], "first"), {key: vec}, jpeg)
    assert not idx.current()
    assert idx.search("subject", {SUBJECT: vectors[SUBJECT]}, "", 1, 0.5)[0].clip_cosine is None
    np.savez(idx.cache, version="other")
    assert not idx.current()
    fake = Fake(None)
    build(tmp_path, fake)
    build(tmp_path, fake)
    assert fake.calls == 1
    ctx = idx.prepare_query(photo, photo, "", "", "户外", eligible=lambda _: False)
    assert not ctx.category and np.array_equal(ctx.intent, coords[2])
    ctx = idx.prepare_query(photo, photo, "", "", "")
    assert ctx.category == LABELS[0] and ctx.intent is None
    (hit,) = idx.search("subject", vectors, ctx.category, 5, 0.5, context=ctx)
    assert hit.encoder.startswith(VERSION) and hit.clip_cosine == 1
    (design,) = idx.search("design", vectors, ctx.category, 5, 0.28, context=ctx)
    assert 0 < design.design_quality <= 1
    assert design.design_quality == ctx.backend.galleries["design"].quality[0]
    idx.ocr.write_text(json.dumps({hashlib.sha256(jpeg).hexdigest(): [1, 4, 1]}))
    with pytest.raises(StudioError):
        idx.search("design", vectors, ctx.category, 5, 0.28, context=ctx)
    fresh = idx.prepare_query(photo, photo, LABELS[1], "", "")
    assert fresh.explicit and fresh.category == LABELS[1]
    assert not idx.search("design", vectors, fresh.category, 5, 0.28, context=fresh)
    assert not idx.search("subject", vectors, fresh.category, 5, 0.5, context=fresh)
    idx.ocr.write_text("malformed")
    assert idx.current().galleries["design"].assets[0].asset_id == "a"
    np.savez(idx.cache, version=VERSION, keys=["a"], vectors=np.zeros((1, 512), dtype=np.float32))
    assert idx.current() is None
    build(tmp_path, fake)
    assert fake.calls == 2 and idx.current() is not None


def test_linked_design_uses_only_eligible_same_product_and_category():
    names = ["音箱", "彩妆", "游戏耳机", "入耳式耳机", "头戴式耳机", "小零食"]
    assets = [Asset("subject", str(i), "a", name, "") for i, name in enumerate(names)]
    subjects = Gallery(assets, np.eye(len(names)), np.array([]), {}, np.array([]), np.array([]))
    details = [Asset("design", a.asset_id, "a", a.category, "") for a in assets]
    details.append(Asset("design", "other", "b", "音箱", ""))
    full = semantic_index.linked_subjects(details, subjects)
    np.testing.assert_array_equal(full[:-1], subjects.semantic)
    assert not full[-1].any()
    mask = np.arange(len(names)) != 1
    filtered = semantic_index.linked_subjects(details, subjects, mask)
    assert not filtered[1].any() and not filtered[-1].any()
    np.testing.assert_array_equal(filtered[0], full[0])
    assert semantic_index.linked_subjects(details, subjects, np.zeros(len(names), bool)) is None
