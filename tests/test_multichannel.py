import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from app.application.retrieval.fusion import consensus, rrf, terms
from app.application.retrieval.semantic_search import LABELS, Gallery, Query, rank
from app.domain.retrieval.visual import Asset
from app.infrastructure.config import Settings
from app.infrastructure.embedding.clip_model import VERSION
from app.infrastructure.embedding.visual_encoder import DIMS, SUBJECT
from app.infrastructure.queue.checkpoints import Encoder, decode
from app.infrastructure.vector import semantic_index
from app.infrastructure.vector.multi_cache import publish, read_vectors
from app.infrastructure.vision.paddle import boxes, decode_ctc


def test_rrf_independent_ranks():
    order = np.arange(3)
    values = rrf(3, [(1, order), (2, order[::-1]), (0.5, [1])])
    assert values[0] == pytest.approx(1 / 31 + 2 / 33)
    assert values[1] == pytest.approx(3 / 32 + 0.5 / 31)
    assert np.argmax(values) == 1
    assert "花生" not in terms("多彩花生") and terms("花生") <= terms("多彩花生")
    assert not terms("123 + @")


def test_ocr_detector_and_blank_repeat():
    prob = np.zeros((48, 128))
    prob[8:16, 16:86] = 0.95
    prob[30:36, 12:50] = 0.4
    assert len(boxes(prob)) == 1
    alphabet = ["", "花", "生"]
    scores = np.eye(3)[[0, 1, 1, 0, 1, 2]]
    assert decode_ctc(scores, alphabet) == "花花生"
    assert not decode_ctc(scores * 0.48, alphabet)
    with pytest.raises(ValueError):
        decode_ctc(scores, [""])


def test_consensus_excludes_product_and_respects_explicit():
    base, actual = LABELS[0:2]
    labels = np.array([0] * 12 + [1] * 5)
    score = np.linspace(1, 0.6, 17)
    cls = np.eye(len(LABELS))[1]

    def vote(expl, mask):
        return consensus(base, expl, "", labels, mask, score, score, score, cls, "")

    assert vote("", labels == 1) == actual
    assert vote(base, labels == 1) == base
    assert vote("", labels == 0) == base
    assert vote("", labels == -1) == base


def test_rrf_additional_candidate_strict_mask_and_checkpoint():
    bank = {
        "sig": np.eye(3),
        "dino": np.eye(3),
        "terms": [terms("coat")] * 3,
        "eligible": np.array([True, True, False]),
    }
    g = Gallery(
        [],
        np.array([[0.36], [0.93], [1.0]]),
        np.array([0, 1, 0]),
        {},
        np.ones((3, len(LABELS))),
        np.ones(3),
        multi=bank,
    )
    q = Query(np.ones(1), LABELS[0], True, None, None)
    raw = {
        "sig": np.array([0.8, 0.6, 0.9]),
        "dino": np.array([0.7, 0.5, 0.9]),
        "tokens": list(terms("coat")),
        "intent": None,
    }

    def ranks(q):
        return rank(g, q, np.ones(3) * 0.3, design=False, strict=True)[0].tolist()

    assert ranks(q) == [2]
    assert ranks(replace(q, multi=raw)) == [0]
    backed = decode(Encoder().encode(raw), None)
    assert ranks(replace(q, multi=backed)) == [0]
    assert ranks(replace(q, multi={**raw, "sig": np.zeros(3)})) == []


def test_cache_order_and_integrity(tmp_path):
    path = tmp_path / "cache.npz"
    s = np.eye(2, 768, dtype="f")
    d = np.eye(2, 384, dtype="f")
    publish(path, dict(zip(("a", "b"), zip(s, d, strict=True), strict=True)), ["b", "a"])
    assert np.array_equal(read_vectors(path)["a"][1], d[0])
    with pytest.raises(ValueError):
        publish(path, {"a": (s[1], d[1] * 0)}, ["a"])
    assert len(read_vectors(path)) == 2


def test_no_multichannel_weights_preserves_clip(tmp_path, monkeypatch):
    unit = np.eye(1, 512, dtype=np.float32)

    class Clip:
        def __init__(self, root):
            pass

        def images(self, images):
            return np.repeat(unit, len(images), axis=0)

        def prototypes(self):
            return np.eye(len(LABELS), 512), unit, unit

        def texts(self, phrases):
            return self.images(phrases)

    monkeypatch.setattr(semantic_index, "ClipModel", Clip)
    idx = semantic_index.SemanticIndex(tmp_path, tmp_path / "clip", multichannel=True)
    idx.online_model()
    image = Image.new("RGB", (48, 48))
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    vectors = {SUBJECT: unit[0, : DIMS[SUBJECT]], VERSION: unit[0]}
    idx.upsert(Asset("subject", "a", "product", LABELS[0], "sample"), vectors, buf.getvalue())
    q = idx.prepare_query(image, image, LABELS[0], "", "")
    assert q.multi is None
    hits = idx.search("subject", vectors, q.category, 5, 0.5, context=q)
    assert hits[0].encoder == VERSION + "+" + SUBJECT
    # A checkpoint may carry a query from a previous embedding dimension.
    g = q.backend.galleries["subject"]
    upgraded = replace(g, multi={"sig": np.ones((1, 768))})
    stale = replace(
        q, multi={"sig": np.ones(64)}, backend=replace(q.backend, galleries={"subject": upgraded})
    )
    restored = idx.search("subject", vectors, q.category, 5, 0.5, context=stale)
    assert restored[0].encoder == hits[0].encoder
    assert restored[0].score == hits[0].score


def test_mode_switch(monkeypatch):
    monkeypatch.setenv("STUDIO_MULTICHANNEL", "off")
    assert Settings.load().multichannel is False


def test_fewer_than_five_counts_as_miss():
    from eval.multichannel_report import overview

    row = {
        "case": {"category": "眼影"},
        "identified": "彩妆",
        "steps": {"inspect_product": 1.23},
        "subject": [{"category": "眼影"}] * 3,
        "design": [{"category": "唇妆"}],
        "ocr_terms": 2,
    }
    got = overview([row])
    assert got["subject"] == 3 and got["subject_missing"] == 2
    assert got["design"] == got["identified"] == 0 and got["design_missing"] == 4


def test_refuses_broken_model_and_uses_only_incremental_misses(tmp_path):
    from app.infrastructure.embedding.multichannel_weights import verify
    from app.infrastructure.vector.multi_cache import encode_missing

    bad = tmp_path / "det.onnx"
    bad.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        verify(bad)
    pic = io.BytesIO()
    Image.new("RGB", (32, 32), "navy").save(pic, "JPEG")
    cache = {"original": (np.ones(768), np.ones(384))}
    calls = []

    class Model:
        def images(self, images):
            calls.append(len(images))
            return np.eye(len(images), 768), np.eye(len(images), 384)

    for _ in range(2):
        encode_missing(cache, {"original": b"skip", "new": pic.getvalue()}, Model())
    assert calls == [1] and len(cache) == 2


def test_real_ocr_if_installed():
    from PIL import ImageDraw, ImageFont

    from app.infrastructure.config import ROOT
    from app.infrastructure.vision.paddle import PaddleReader

    models = ROOT / "runtime/models/multichannel"
    if not (models / "det.onnx").exists():
        pytest.skip("Optional PP-OCR models not installed")
    image = Image.new("RGB", (600, 240), "white")
    ImageDraw.Draw(image).text(
        (32, 48), "TRAVEL MUG", font=ImageFont.load_default(size=64), fill="black"
    )
    assert "TRAVEL" in PaddleReader(models).read(image).upper()


def test_packaging_ocr_and_chinese_intent_rank_without_raw_scores():
    labels = np.full(3, 0)
    gallery = Gallery(
        [],
        np.full((3, 1), 0.8),
        labels,
        {},
        np.ones((3, len(LABELS))),
        np.full(3, 0.8),
        multi={
            "sig": np.eye(3),
            "dino": np.eye(3),
            "eligible": np.ones(3, dtype=bool),
            "terms": [terms("甲壳"), terms("乙类"), terms("多彩花生")],
        },
    )
    features = {
        "sig": np.ones(3),
        "dino": np.ones(3),
        "tokens": list(terms("花生")),
        "intent": np.array([0, 0, 1]),
    }
    query = Query(np.ones(1), LABELS[0], False, None, None, multi=features)
    ids, scores, raw = rank(gallery, query, np.ones(3), design=True, strict=False)
    assert ids[0] == 2 and (scores <= 1).all() and np.allclose(raw, 0.8)


def test_export_includes_largest_regression():
    from eval.multichannel_preview import highlight

    def case(ident, subject):
        stats = {"subject": 5, "design": 4, "identified": 1}
        return {
            "id": ident,
            "clip": {"stats": stats},
            "rrf": {"stats": {**stats, "subject": subject}},
        }

    selected, space = highlight([case("P001", 4), case("B001", 0)])
    assert selected["id"] == "B001" and space == "subject"
