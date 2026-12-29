"""策划资料只来自版本化的本地知识包。查询文字、商品文案和检索网页不拼入提示词。"""

import hashlib
import math
import os
import re
import tomllib
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.application.harness.trace import measured
from app.domain.design.art import Citation, Family, Frame, Stage
from app.domain.retrieval.visual import DesignTextEncoder

ROLES = ("scene", "feature", "detail")
ROOT = Path(__file__).resolve().parents[3] / "knowledge" / "design"


class Card(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    id: str = Field(pattern=r"^[a-z][a-z-]{1,40}$")
    title: str = Field(min_length=1, max_length=20)
    guidance: str = Field(min_length=4, max_length=96)
    tags: str = Field(min_length=2, max_length=160)
    family: Family | Literal["any"] = "any"
    aspect: Literal["any", "tall", "wide", "square"] = "any"
    loose: bool = False


class DirectionCard(Card):
    role: Literal["scene", "feature", "detail"]
    setting: Literal["sunlit", "botanical", "comic", "silk", "prism", "linen"]
    anchor: Literal["left", "right", "center"]
    focus: Literal["occasion", "feature", "name", "detail"]


class CraftCard(Card):
    role: Literal["craft"]
    scale: int = Field(ge=70, le=94)
    split: int = Field(ge=45, le=65)
    lift: int = Field(ge=-6, le=6)
    typeface: Literal["bold", "serif"]
    light_axis: Literal["diagonal", "halo", "window"]


class SceneryCard(Card):
    role: Literal["scenery"]
    affinity: list[Family] = Field(default_factory=list)
    prefer: Literal["scene", "feature", "detail"]
    stage: Stage


PURPOSE = {"scene": "主海报 光影场景", "feature": "商品卖点 醒目节奏", "detail": "细节 取景特写"}


def family_for(*texts, food=False):
    if food:
        return "snack"
    for text in texts:
        for family, terms in (
            (
                "beauty",
                "美妆|香水|护肤|口红|唇|彩妆|面霜|粉底|眼影|精华|乳液|洁面|面膜|防晒|化妆|美容|腮红|睫毛|眼霜|serum|lipstick|perfume",
            ),
            (
                "digital",
                "数码|电子|耳机|音响|音箱|电脑|键盘|鼠标|相机|手表|充电|手机|麦克风|耳麦|headphone|earbuds|keyboard",
            ),
            (
                "living",
                "杯|水瓶|锅|牙刷|灯|壶|家居|日用|毛巾|餐具|家具|清洁|收纳|台扇|纸巾|洗发|枕|bottle|toothbrush",
            ),
        ):
            if re.search(terms, text, re.IGNORECASE):
                return family
    return "general"


def terms(text):
    for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower()):
        if token.isascii() or len(token) == 1:
            yield token
        else:
            yield from (token[i : i + 2] for i in range(len(token) - 1))


EncoderFactory = Callable[[], DesignTextEncoder]


class Knowledge:
    def __init__(self, root: Path, encoder_factory: EncoderFactory | None = None):
        self.encoder_factory = encoder_factory
        self._lock = Lock()
        self._index = None
        self._offline = "" if encoder_factory else "语义检索已关闭"
        self.cards = {}
        self.docs = {}
        self.versions = {}
        df = Counter()
        for path in sorted(root.glob("*.toml")):
            raw = path.read_bytes()
            data = tomllib.loads(raw.decode())
            version = data["version"]
            if not re.fullmatch("v[1-9][0-9]*", version):
                raise ValueError("设计资料版本无效")
            for row in data["card"]:
                cls = {"craft": CraftCard, "scenery": SceneryCard}.get(row["role"], DirectionCard)
                card = cls.model_validate(row)
                if card.id in self.cards:
                    raise ValueError("设计资料编号重复")
                self.cards[card.id] = card
                self.versions[card.id] = version + "-" + hashlib.sha256(raw).hexdigest()[:12]
                counts = Counter(terms(card.tags + " " + card.title + " " + card.guidance))
                self.docs[card.id] = counts
                df.update(counts.keys())
        for role in (*ROLES, "craft", "scenery"):
            if not any(
                c.role == role and c.family == c.aspect == "any" and not c.loose
                for c in self.cards.values()
            ):
                raise ValueError(f"缺少通用设计资料 {role}")
        self.avg = sum(c.total() for c in self.docs.values()) / len(self.docs)
        self.idf = {t: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def bm25(self, doc, query):
        k = 1.2 * (0.25 + 0.75 * doc.total() / self.avg)
        return sum(self.idf[t] * doc[t] * 2.2 / (doc[t] + k) for t in sorted(query) if t in doc)

    def _similarities(self, facts, request):
        # 每一版资料只编码一次。用户查询仅在内存中推理，不缓存原文。
        with self._lock:
            if not self._offline and self._index is None:
                try:
                    encoder = self.encoder_factory()
                    vectors = encoder.encode(
                        [
                            f"{card.title}。{card.guidance} {card.tags}"
                            for card in self.cards.values()
                        ]
                    )
                    self._index = encoder, vectors
                except FileNotFoundError:
                    self._offline = "本机未安装设计语义模型"
                except Exception:  # noqa: BLE001 — 隔离可选推理后端的原生异常，不公开文件路径
                    self._offline = "设计语义模型校验或加载失败"
        if self._offline:
            return {}, "", self._offline
        encoder, vectors = self._index
        try:
            queries = [
                f"为这个句子生成表示以用于检索相关文章：{purpose} {request[:180]} {facts[:48]}"
                for purpose in PURPOSE.values()
            ]
            scores = (encoder.encode(queries) @ vectors.T).clip(-1, 1)
            return (
                {
                    role: dict(zip(self.cards, row, strict=True))
                    for role, row in zip(ROLES, scores, strict=True)
                },
                encoder.version,
                "",
            )
        except Exception:  # noqa: BLE001 — 单次推理失败不影响下一轮
            return {}, "", "本轮设计向量计算失败"

    @measured("retrieval.design_knowledge")
    def retrieve(self, family, ratio, facts="", request="", loose=False, *, with_stage=False):
        aspect = "tall" if ratio < 0.75 else "wide" if ratio > 1.24 else "square"
        context, wanted = set(terms(facts)), set(terms(request[:600]))
        evidence = {}
        similarities, encoder, fallback = self._similarities(facts, request)
        used_patterns = set()
        for role in ROLES:
            picks = {}
            allowed = {role, "craft"}
            if with_stage:
                allowed.add("scenery")
            for c in self.cards.values():
                if (
                    c.role not in allowed
                    or c.family not in (family, "any")
                    or c.aspect not in (aspect, "any")
                    or (c.loose and not loose)
                ):
                    continue
                doc = self.docs[c.id]
                lexical = self.bm25(doc, context) * 0.35 + self.bm25(doc, wanted)
                cosine = float(similarities[role][c.id]) if similarities else None
                # BM25 饱和后融合余弦，避免长提示词淹没语义或商品约束。
                score = 10 * lexical / (lexical + 6)
                if cosine is not None:
                    score += 18 * (cosine - 0.45)
                if c.role == "scenery":
                    score += 3.5 * (role == c.prefer)
                    if role == c.prefer and family in c.affinity:
                        score += 3 if not request.strip() else 0.8
                    if c.stage.pattern in used_patterns and "统一风格" not in request:
                        score -= 12
                score += 5 * (c.family == family) + 4 * (c.aspect == aspect)
                score += 8 * (role == "detail" and c.id == "close") + 8 * (
                    role == "scene" and c.loose
                )
                score += 0.8 * (c.id in ("focus", "macro", "hero"))
                score += 7 * any(tag in request for tag in c.tags.split() if len(tag) >= 2)
                ref = Citation(
                    id=c.id,
                    version=self.versions[c.id],
                    title=c.title,
                    guidance=c.guidance,
                    score=round(score, 3),
                    bm25=round(lexical, 3),
                    cosine=round(cosine, 4) if cosine is not None else None,
                    encoder=encoder,
                    fallback=fallback,
                )
                if c.role not in picks or ref.score > picks[c.role].score:
                    picks[c.role] = ref
            evidence[role] = [picks[role], picks["craft"]]
            if with_stage:
                stage = picks["scenery"]
                evidence[role].append(stage)
                used_patterns.add(self.cards[stage.id].stage.pattern)
        return evidence

    def frame(self, refs, *, with_craft=True):
        design, craft = (self.cards[r.id] for r in refs[:2])
        stage = self.cards[refs[2].id].stage if len(refs) > 2 else None
        frame = Frame(setting=design.setting, anchor=design.anchor, focus=design.focus, stage=stage)
        if with_craft:
            for key in ("scale", "split", "lift", "typeface", "light_axis"):
                setattr(frame, key, getattr(craft, key))
        return frame


@lru_cache(maxsize=2)
def knowledge(encoder_factory: EncoderFactory | None = None) -> Knowledge:
    """按编码器工厂共享只读资料和本地索引。未装配模型时只检索关键词。"""
    return Knowledge(ROOT, None if os.getenv("STUDIO_DESIGN_SEMANTIC") == "0" else encoder_factory)


def vision_context(evidence, *, ratio=None, takes=None, request="", library=None):
    if not evidence:
        return ""
    rows = ["以下为本地设计资料，仅作视觉建议，优先匹配图0。"]
    # 只传数值约束与枚举，不透传用户原话、图片路径、附图、OCR 或竞品描述。
    if ratio is not None:
        rows.append(
            f"实物宽高比 {ratio:.2f}。优先{'宽幅上下' if ratio > 1.07 else '完整商品侧排'}构图。"
        )
    if takes is not None:
        whole = sum(t.use == "whole" for t in takes)
        macro = sum(t.use == "macro" for t in takes)
        arcs = sum(bool(getattr(t, "rim", None)) for t in takes)
        if arcs:
            rows.append(
                f"已核验袋内可见弧面 {arcs} 处，只可在陶碗或纸托前沿后展示局部。不可散落、复制或补画。为器皿预留下方空间。"
            )
        else:
            rows.append(
                f"已核验完整散装实物 {whole} 处，可用特写 {macro} 处。无整粒禁止选餐盘或纸船。"
            )
        views = [
            label
            for role, label in (("side", "侧面"), ("back", "背面"))
            if any(t.use == "view" and t.source == role for t in takes)
        ]
        if views:
            rows.append(
                "另有"
                + "、".join(views)
                + "实拍。卖点和细节镜头为完整视角留出展示区，不推断不可见部分。"
            )
    else:
        rows.append("摆盘素材尚待核验，prop 只表达意向，不能假定存在完整食品。")
    for phrase, constraint in (
        ("统一风格", "统一全套视觉语言"),
        ("大标题", "优先短行大字"),
        ("只展示包装", "不加道具"),
        ("简约", "降低装饰密度"),
    ):
        if phrase in request:
            rows.append(constraint + "。")
    for role in ROLES:
        items = evidence[role]
        f = (library or knowledge()).frame(items)
        rows.append(
            f"{role} · "
            + " ".join(ref.guidance for ref in items)
            + f" 建议 scale={f.scale}, split={f.split}, lift={f.lift}, typeface={f.typeface}, light_axis={f.light_axis}。"
            + (f" stage={f.stage.model_dump_json()}" if f.stage else "")
        )
    rows.append(
        "保持指定的 JSON 结构。stage 嵌套在各自分镜中，不能将资料编号、摘要或解释写进输出。"
    )
    return "\n" + "\n".join(rows)
