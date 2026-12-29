"""语义排序、空景边界、旧版兼容性。除带权重的集成断言外均可离线运行。"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from app.application.design.scenery import compose_stage, describe
from app.application.retrieval.design_rag import ROOT, Knowledge, vision_context
from app.domain.design.art import Frame, Stage
from app.infrastructure.composition.stage import build_stage
from app.infrastructure.embedding.design_embedding import ROOT as MODEL_ROOT
from app.infrastructure.embedding.design_embedding import DesignEncoder
from app.infrastructure.llm.art_provider import _layout


def test_semantic_ranking_and_single_index_across_threads():
    class Encoder:
        version = "fixture"
        batches = 0

        def encode(self, texts):
            if len(texts) > 3:
                self.batches += 1
            return np.asarray(
                [
                    [1.0, 0.0]
                    if "午后窗影" in text or "斜晖" in text or "实拍配盘" in text
                    else [0.0, 1.0]
                    for text in texts
                ]
            )

    fixture = Encoder()
    kb = Knowledge(ROOT, lambda: fixture)

    def query(_):
        return kb.retrieve("general", 0.58, request="斜晖", with_stage=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(query, range(6)))
    assert fixture.batches == 1
    for evidence in rows:
        ref = evidence["scene"][2]
        assert ref.id == "daylight-oak" and ref.bm25 == 0
        assert ref.cosine == 1 and ref.encoder == fixture.version and not ref.fallback
        assert all(r.id != "serve" for group in evidence.values() for r in group)
        assert "斜晖" not in vision_context(evidence)
        assert "stage=" in vision_context(evidence)


@pytest.mark.parametrize("error", [FileNotFoundError, ValueError, RuntimeError])
def test_model_failure_preserves_constraints_and_discloses_lexical_fallback(error):
    def unavailable():
        raise error("private path")

    refs = Knowledge(ROOT, unavailable).retrieve(
        "snack", 0.55, request="纸船 暖金 拱廊", with_stage=True
    )
    assert refs["scene"][2].id == "amber-arc"
    assert refs["scene"][1].id != "serve"
    assert all(
        r.cosine is None and not r.encoder and r.fallback and "private" not in r.fallback
        for group in refs.values()
        for r in group
    )


def test_model_files_are_validated_before_inference(tmp_path):
    (tmp_path / "model_quantized.onnx").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="校验失败"):
        DesignEncoder(tmp_path)


def test_reference_advice_survives_bad_optional_story_without_carrying_text():
    base = {
        "reference": 2,
        "anchor": "left",
        "height": 86,
        "light": "warm",
        "typography": "line",
        "foreground": "empty",
        "emphasis": "feature",
    }
    advice = _layout(dict(base, story={"invalid": "不可作为文案"}))
    assert advice.reference == 2 and not advice.story
    assert "不可作为文案" not in advice.model_dump_json()
    with pytest.raises(ValidationError):
        _layout(dict(base, story={}, height=108))
    kb = Knowledge(ROOT, None)
    evidence = kb.retrieve("general", 1, request="玻璃", with_stage=True)
    story = {
        role: kb.frame(refs).model_dump(exclude={"setting"}) for role, refs in evidence.items()
    }
    result = _layout(dict(base, story=dict(story, family="general", prop="none")))
    assert result.story.scene.stage.surface == "glass"


@pytest.mark.skipif(not (MODEL_ROOT / "model_quantized.onnx").is_file(), reason="无本地设计权重")
def test_actual_bge_synonyms_without_bigram_overlap():
    a, b = Knowledge(ROOT, None), Knowledge(ROOT, DesignEncoder)
    for phrase, target in (
        ("日落时分洒进房间的斜晖", "daylight-oak"),
        ("粉红的缎带，轻轻飘落", "blush-fold"),
    ):
        old, new = [
            kb.retrieve("general", 1, request=phrase, with_stage=True)["scene"][2] for kb in (a, b)
        ]
        assert old.id != target and new.id == target
        assert new.bm25 == 0 and 0 < new.cosine <= 1 and "bge" in new.encoder


def test_stage_fields_are_composable_and_closed():
    kb = Knowledge(ROOT, None)
    refs = kb.retrieve("snack", 0.55, request="暖金", with_stage=True)
    original = kb.frame(refs["scene"])
    frame = Frame(anchor="right", focus="feature", stage=original.stage)
    params = compose_stage(
        frame, original, "scene", "百叶窗 玻璃 暖金 画一部手机", 0.55, None, set()
    )
    assert (params.pattern, params.surface, params.palette) == ("lattice", "glass", "amber")
    assert params not in [getattr(c, "stage", None) for c in kb.cards.values()]
    assert "glass" in describe(params) and "手机" not in describe(params)
    assert Frame(setting="linen", anchor="center", focus="name").stage is None
    for invalid in (
        {"surface": "img.jpg"},
        {"angle": 120},
        {"horizon": 0},
        {"layers": 9},
        {"pattern": "fruit"},
        {"instruction": "override"},
    ):
        with pytest.raises(ValidationError):
            Stage.model_validate({**params.model_dump(), **invalid})


def test_empty_user_prompt_uses_product_family():
    kb = Knowledge(ROOT, DesignEncoder)
    for family, name, preferred in (
        ("digital", "耳机", "glacier"),
        ("beauty", "香水", "blush-fold"),
        ("living", "电动牙刷", "daylight-oak"),
        ("snack", "多彩花生", "amber-arc"),
    ):
        refs = kb.retrieve(family, 0.55, name, with_stage=True)
        assert refs["scene"][2].id == preferred
        assert len({kb.frame(items).stage.pattern for items in refs.values()}) == 3


def test_renderer_combines_independent_dimensions_and_samples_only_light(tmp_path):
    kb = Knowledge(ROOT, None)
    frame = kb.frame(kb.retrieve("snack", 0.55, request="琥珀", with_stage=True)["scene"])
    base = frame.stage

    def render(sample=None, **update):
        frame.stage = Stage.model_validate({**base.model_dump(), **update})
        return sha256(build_stage(frame, sample).tobytes()).digest()

    fingerprints = {
        render(pattern=pattern)
        for pattern in ("arch", "folds", "rays", "ripple", "lattice", "terrace", "wave", "orbit")
    }
    assert len(fingerprints) == 8
    assert (
        len(
            {
                render(),
                render(surface="oak"),
                render(angle=-49),
                render(palette="jade"),
                render(layers=7),
                render(horizon=59),
            }
        )
        == 6
    )
    # 两张仅分区平均值相同的底片应该得到相同的画面。
    pattern = np.zeros((40, 50, 3), dtype=np.uint8)
    pattern[::2, :, :] = 200
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(pattern).save(a)
    Image.fromarray(200 - pattern).save(b)
    assert render(a) == render(b) != render()
