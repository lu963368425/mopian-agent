"""Offline functional tests for commercial reflow, safety guards, and evaluation split."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace as Record

import numpy as np
import pytest
from PIL import Image

from app.application.evaluation.campaign import accept, review_campaign
from app.application.evaluation.set_review import invalidate_review
from app.domain.design.models import AdAssessment, Kind, StudioError
from eval.blind import load_blind
from eval.suite import load_cases


def test_separate_balanced_queries():
    blind = load_blind()
    assert len(blind) == 42
    assert set(Counter(c["category"] for c in blind).values()) == {2}
    for key in ("key", "sha256"):
        assert not {c[key] for c in blind} & {c[key] for c in load_cases()}


@pytest.mark.parametrize(
    "bad",
    ["identity", "contrast", "source_match", "repetition", "relevance", "appeal", "long_edge"],
)
def test_reject_despite_other_improvements(bad):
    a = AdAssessment(identity=0.84, appeal=3.7, relevance=0.05, repetition=0.6)
    b = AdAssessment(identity=0.85, appeal=4.3, relevance=0.07, repetition=0.25)
    check = Record(source_match=True, contrast=7, long_edge=0.86, crop=False)
    assert accept(a, b, check)
    setattr(
        b if hasattr(b, bad) else check,
        bad,
        {
            "identity": 0.7,
            "contrast": 2,
            "source_match": False,
            "repetition": 0.85,
            "relevance": -0.1,
            "appeal": 3.4,
            "long_edge": 0.4,
        }[bad],
    )
    assert not accept(a, b, check)


class Plan(Record):
    def model_copy(self, deep):
        assert deep
        return deepcopy(self)


def sample(tmp):
    for k in Kind:
        Image.new("RGB", (98, 98), "red").save(tmp / f"{k}.jpg")

    def variant(title):
        return Record(
            frame=True, ad_score=4.4, score=87, photo=False, metrics={}, anchor="left", title=title
        )

    rows = [variant("old"), variant("new")]
    return Plan(
        production=Record(candidates={"detail": rows}, unified=False, repairs={}),
        review=None,
        creative=Record(options={"detail": rows}),
        shots=[Record(kind=Kind.DETAIL, label="细节图")],
        checks={
            "detail": Record(
                source_match=True,
                contrast=7,
                take_ids=[0],
                crop=False,
                particles=0,
                long_edge=0.9,
                attempts=1,
            )
        },
    )


class Local:
    def __init__(self, mode):
        self.mode = mode
        self.judge = self
        self.renders = 0

    def campaign(self, images, prompts):
        n = len(images)
        if self.mode == "offline" or (self.mode == "retry_failed" and n == 1):
            raise RuntimeError("offline")
        return (
            np.tile([1.0, 0.0], (n, 1)),
            np.full(n, 3.0 if n == 4 else 4.4),
            np.zeros((n, len(prompts))),
        )

    def render(self, folder, test, shot, *, destination):
        self.renders += 1
        assert shot.kind == Kind.DETAIL and test.creative.options["detail"][0].title == "new"
        if self.mode == "unsafe":
            raise StudioError("bad frame")
        if self.mode == "lost":
            test.checks["detail"].take_ids = []
        if self.mode == "low_contrast":
            test.checks["detail"].contrast = 2
        for suffix in ("", "-small"):
            Image.new("RGB", (98, 98), "blue").save(destination / f"detail{suffix}.jpg")


@pytest.mark.parametrize(
    ("mode", "status"),
    [
        ("ok", "replaced"),
        ("unified", "passed"),
        ("unsafe", "retained"),
        ("offline", "unavailable"),
        ("lost", "retained"),
        ("low_contrast", "retained"),
        ("retry_failed", "retained"),
    ],
)
def test_delivery_and_rollback(tmp_path, mode, status):
    plan = sample(tmp_path)
    plan.production.unified = mode == "unified"
    local = Local(mode)
    before = {k: (tmp_path / f"{k}.jpg").read_bytes() for k in Kind}
    review_campaign(local, plan, None, tmp_path, lambda *_: None)
    assert plan.commercial_review.status == status
    assert local.renders == int(mode not in ("unified", "offline"))
    for k in Kind:
        assert ((tmp_path / f"{k}.jpg").read_bytes() != before[k]) == (
            k == Kind.DETAIL and status == "replaced"
        )
    assert plan.creative.options["detail"][0].title == ("new" if status == "replaced" else "old")
    assert (tmp_path / "detail-small.jpg").is_file() == (status == "replaced")
    assert not list(tmp_path.glob(".review-*"))
    invalidate_review(plan)
    assert plan.commercial_review is None


def test_publish_only_checked_ids_in_one_transaction(tmp_path, monkeypatch):
    import hashlib
    import sqlite3
    from contextlib import closing

    from eval.suite import FILES, save
    from scripts import publish_designs as publish

    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(publish, "RUNTIME", tmp_path)
    monkeypatch.setattr(publish, "EXPANDED", stage)
    rows = [{"asset": "ad", "key": "brand:17"}]
    key = hashlib.sha256(b"photo").hexdigest()
    save(stage / FILES[2], {key: [0, 0, 0]})
    save(tmp_path / FILES[2], {"old": [1, 2, 0]})

    def new():
        return sqlite3.connect((tmp_path / FILES[0]).as_uri(), uri=True)

    for dbpath in (stage / FILES[0], tmp_path / FILES[0]):
        with closing(sqlite3.connect(dbpath)) as conn, conn:
            conn.executescript("""
              CREATE TABLE media(id, space, product_id, jpeg);
              CREATE TABLE embeddings(id, encoder);
              CREATE TABLE market_media(id);
              CREATE TABLE market_origins(id);
              CREATE TABLE mysql_image_sync(asset_id);
            """)
            if dbpath.parent == stage:
                conn.executescript("""
                  INSERT INTO media VALUES('ad','design','brand:17',X'70686F746F');
                  INSERT INTO embeddings VALUES('ad','visual'),('ad','clip');
                  INSERT INTO market_media VALUES('ad'),('unrelated');
                  INSERT INTO market_origins VALUES('ad');
                  INSERT INTO mysql_image_sync VALUES('ad');
                """)
    with closing(new()) as conn:
        with pytest.raises(ValueError, match="wrong product"), conn:
            publish.copy_vectors(conn, [*rows, {"asset": "bad"}], write=True)
        assert conn.execute("SELECT COUNT(*) FROM media").fetchone() == (0,)
    for expected in (["ad"], []):
        with closing(new()) as conn, conn:
            ids, ocr = publish.copy_vectors(conn, rows, write=True)
            assert ids == expected and set(ocr) == {"old", key}
            assert conn.execute("SELECT * FROM market_media").fetchall() == [("ad",)]
