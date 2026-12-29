from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.application.retrieval.semantic_search import LABELS, Gallery, Query, rank
from app.application.retrieval.snack_search import KINDS, infer_snack
from app.domain.catalog.snacks import SNACK, Snack, snack_type
from app.domain.retrieval.references import category_for
from app.domain.retrieval.visual import Asset
from app.infrastructure.vector import semantic_index


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("海苔味薯片", Snack("膨化食品", "薯片")),
        ("综合果仁 mixed beans & dried fruit", Snack("坚果炒货", "每日坚果")),
        ("薯片般的脆肉脯 甄选猪后腿肉", Snack("肉类零食", "猪肉脯")),
        ("果干蜜饯 芒 果 干", Snack("果干蜜饯", "芒果干")),
        ("巧克力威化饼干", Snack("饼干糕点", "威化")),
        ("黑巧克力", Snack("糖果巧克力", "巧克力")),
        ("糖果巧克力", Snack("糖果巧克力")),
        ("牛排味素牛排", Snack("辣味素食", "素肉")),
        ("dried fish", Snack("海味零食", "鱼干")),
        ("奶疙瘩", Snack("乳制零食", "奶制品")),
    ],
)
def test_snack_hierarchy(text, expected):
    assert category_for(text) == SNACK
    assert snack_type(text) == expected


def test_unrelated_products_and_weak_signals():
    assert category_for("坚果手机壳") == "手机壳"
    for text in ("面包车", "花生油", "巧克力味", "零食大礼包"):
        assert not snack_type(text).kind
    signals = np.full(len(KINDS), 0.28)
    assert infer_snack("", "", signals, np.array([0.31]), ["膨化食品"]) == (Snack(), "")
    assert infer_snack("", "", (), np.array([]), []) == (Snack(), "")
    assert infer_snack("芒果干，参考薯片的风格", "鸡爪", (), [], []) == (
        Snack("果干蜜饯", "芒果干"),
        "用户描述",
    )
    assert infer_snack("参考薯片的风格", "鸡爪", (), [], []) == (
        Snack("肉类零食", "鸡爪"),
        "包装品名",
    )


def test_prompt_bias_and_neighbor_agreement():
    background = np.full(len(KINDS), 0.25)
    background[KINDS.index("辣味素食")] = 0.35
    visual = background.copy()
    visual[KINDS.index("膨化食品")] += 0.06
    assert infer_snack("", "", visual, np.array([0.7, 0.69]), ["膨化食品"] * 2, background) == (
        Snack("膨化食品"),
        "图文语义与近邻",
    )


def gallery():
    return Gallery(
        [],
        np.array([[0.8, 0], [0.78, 0], [0.73, 0], [0.28, 0], [0.98, 0]]),
        np.array([LABELS.index(SNACK)] * 4 + [LABELS.index("手表")]),
        {},
        np.zeros((5, len(LABELS))),
        np.array([1, 0.84, 0.8, 1, 1]),
        np.array(["肉类零食", "膨化食品", "膨化食品", "膨化食品", ""]),
        np.array(["肉干", "薯条", "薯片", "薯片", ""]),
    )


@pytest.mark.parametrize("design", [True, False])
def test_ranking_form_subclass_and_weak_candidates(design):
    data = gallery()
    query = Query(np.array([1, 0]), SNACK, False, None, None, "膨化食品", "用户描述", "薯片")
    order, score, cos = rank(data, query, np.full(5, 0.55), design=design, strict=False)
    assert list(order) == [2, 1, 0]
    assert cos[2] < cos[0] and score[2] > score[0]


def test_detail_parent_match_uses_platform_and_sku():
    def item(key):
        return Asset("subject", key, key, SNACK, "薯片")

    sources = SimpleNamespace(
        assets=[item("pdd:a:1"), item("pdd:a:2"), item("pdd:a:2")],
        semantic=np.array([[0.4, 0.9], [1, 0], [0.9, 0.4]]),
    )
    assets = [item(k) for k in ["pdd:a:1", "pdd:a:2", "jd:a:1", "pdd:b:1", "pdd:a:3"]]
    parents = semantic_index.linked_subjects(assets, sources)
    np.testing.assert_allclose(parents, [[0.4, 0.9], [0.95, 0.2], [0, 0], [0, 0], [0, 0]])
    query = Query(np.array([1, 0]), SNACK, False, None, None)

    def ranked(parents):
        return list(
            rank(
                replace(gallery(), parents=parents),
                query,
                np.full(5, 0.55),
                design=True,
                strict=False,
            )[0]
        )

    assert ranked(None) == ranked(np.zeros_like(parents)) == [0, 1, 2]
    assert ranked(parents) == [1, 2, 0]


def test_query_does_not_vote_for_held_out_product(tmp_path, monkeypatch):
    idx = semantic_index.SemanticIndex(tmp_path, tmp_path / "models" / "clip")
    g = replace(gallery(), assets=[Asset("subject", str(i), str(i), SNACK, "") for i in range(5)])
    g = replace(g, semantic=np.pad(g.semantic, ((0, 0), (0, 510))))
    idx.model = SimpleNamespace(images=lambda photos: np.tile(np.eye(1, 512), (2, 1)))
    idx.snack_types = np.tile(0.28 * np.eye(1, 512), (len(KINDS), 1))
    monkeypatch.setattr(idx, "current", lambda: SimpleNamespace(galleries={"subject": g}))
    monkeypatch.setattr(semantic_index, "read_package", lambda *args: "")
    pic = Image.new("RGB", (32, 32))
    ctx = idx.prepare_query(pic, pic, SNACK, "", "", eligible=lambda i: i != "0")
    assert ctx.kind == "膨化食品"
    ctx = idx.prepare_query(pic, pic, SNACK, "", "", eligible=lambda _: False)
    assert ctx.kind == ""
    ctx = idx.prepare_query(pic, pic, SNACK, "", "给薯片做套图", eligible=lambda _: False)
    assert (ctx.kind, ctx.form, ctx.basis) == ("膨化食品", "薯片", "用户描述")
    # 包装补充判断只在未确定大类且有零食近邻时触发。
    monkeypatch.setattr(semantic_index, "read_package", lambda *args: "CHOC LOVER")
    idx.classes = np.zeros((len(LABELS), 512))
    idx.types = np.zeros((len(semantic_index.KINDS), 512))
    ctx = idx.prepare_query(pic, pic, "", "", "")
    assert (ctx.category, ctx.kind) == (SNACK, "糖果巧克力")
    assert idx.prepare_query(pic, pic, "手表", "", "").category == "手表"
    assert not idx.prepare_query(pic, pic, "", "", "", eligible=lambda _: False).category
