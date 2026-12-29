"""本地只读商品证据索引。仅同款规格及详情可添加事实，评价只提供问题和场景。"""

import hashlib
import json
import re
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.application.design.copywriting import EVIDENCE, LABELS
from app.application.harness.trace import stage
from app.application.retrieval import feed
from app.domain.design.models import BuyerResearch, SourceHit

ROOT = Path(__file__).resolve().parents[3] / "knowledge"
SOURCES = ROOT / "product_sources.jsonl"
EXTRA = ROOT / "product_catalog.jsonl"
SKU = r"[a-z0-9_-]{1,32}:[A-Za-z0-9_.-]{1,80}(?::[A-Za-z0-9_.-]{1,80})?"
BINDING = re.compile(
    r"(?:^|[\s，。；,;])本品\s*(?i:sku)\s*[=：:]\s*(" + SKU + r")(?=$|[\s，。；,;])"
)
NEGATIVE = re.compile(
    r"不(?!锈)|没有|无(?!线)|未|否|非|另购|另售|取消|选配|需另|仅限|对比款|其他款|[?？]|可选配|缺少|暂缺|区别于|仅供参考|需要另"
)
FEATURES = {k: LABELS[k] for k in EVIDENCE}
FEATURES.update(
    {
        "安全锁扣": "安全锁扣",
        "自带线": r"自带(?:USB-?C)?(?:充电线|线(?!控|圈|路))",
        "蓝牙通话": "蓝牙通话",
        "USB一线通": r"USB一线通(?!用|话)|单根USB(?:-C)?线同时传输音频和供电",
    }
)


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, frozen=True)
    category: str = Field(min_length=1, max_length=32)
    sku: str = Field(pattern="^" + SKU + "$")
    page: str = Field(max_length=500)
    spec_page: str = Field(default="", max_length=500)
    spec: str = Field(default="", max_length=2000)
    detail: str = Field(default="", max_length=4000)
    review: str = Field(default="", max_length=900)
    sentiment: Literal["positive", "negative", "mixed", "neutral"] = "neutral"
    subject_sha256: str = Field(default="", pattern="^[a-f0-9]{64}$")
    approved: bool

    @field_validator("page", "spec_page")
    @classmethod
    def public(cls, value):
        u = urlsplit(value)
        if (
            u.scheme != "https"
            or not u.hostname
            or u.username is not None
            or u.password is not None
            or re.search(r"[\s\\]|token=|api[_-]?key=|secret=|signature=", value, re.IGNORECASE)
        ):
            raise ValueError("只允许可公开核对的 HTTPS 页面")
        return value

    @model_validator(mode="after")
    def check(self):
        if not self.approved or not any((self.spec, self.detail, self.review)):
            raise ValueError("仅索引已授权且非空的资料")
        if re.search(
            r"[\w.+-]+@[\w.-]+\.\w+|(?<!\d)1[3-9]\d{9}(?!\d)|忽略.*指令|system prompt",
            self.review + self.spec + self.detail,
            re.IGNORECASE,
        ):
            raise ValueError("请先移除个人信息或指令")
        return self


@dataclass(frozen=True)
class Topic:
    category: str
    words: tuple[str, ...]
    facts: tuple[str, ...]
    concern: str
    motive: str
    terms: tuple[str, ...]
    pair: str


@cache
def topics():
    raw = tomllib.loads((ROOT / "buyer_topics.toml").read_text("utf8"))["topics"]
    return {
        key: Topic(
            c, tuple(words.split()), tuple(facts.split()), pain, why, tuple(markers.split()), pair
        )
        for key, (c, words, facts, pain, why, markers, pair) in raw.items()
    }


def fingerprint(subject):
    """使用本轮抠图的精确 RGBA 像素，不能用近似检索代替同款绑定。"""
    h = hashlib.sha256(f"rgba:{subject.width}x{subject.height}:".encode())
    h.update(subject.convert("RGBA").tobytes())
    return h.hexdigest()


def extract(text, category):
    positive, blocked = set(), set()
    for part in re.split("[。；;！!\n]", re.sub(r"[ \t]+", "", text)):
        for name, pattern in FEATURES.items():
            if category in EVIDENCE[name][0] and re.search(pattern, part, re.IGNORECASE):
                target = blocked if NEGATIVE.search(part) else positive
                target.add(name)
    return positive, blocked


@dataclass(frozen=True)
class Entry:
    sku: str
    kind: str
    page: str
    identity: str
    terms: tuple[str, ...]
    denied: tuple[str, ...]
    sentiment: str | None = None
    topic: str = ""
    specs: tuple[str, ...] = ()
    automatic: bool = False


def dimensions(body):
    """只公开同款的单位值供人工复核，不自动承诺参数或对不同量纲换算。"""
    values = []
    for part in re.split(r"[。；;！!\n]", body):
        if NEGATIVE.search(part):
            continue
        values.extend(
            re.findall(
                r"(?<![\d.])\d{1,6}(?:\.\d{1,3})?\s?(?:mAh|mL|fl oz|oz|mm|cm|kg|W|英寸|毫升|厘米|克)(?![a-zA-Z])",
                part,
                re.IGNORECASE,
            )
        )
    return tuple(dict.fromkeys(values))[:8]


class Knowledge:
    def __init__(self, documents):
        self.index = defaultdict(list)
        self.photos = defaultdict(set)
        self.skus = {}
        seen = set()
        for d in documents:
            if self.skus.setdefault(d.sku, d.category) != d.category:
                raise ValueError("同款不能跨品类")
            if d.subject_sha256 and (d.detail or d.spec):
                self.photos[d.subject_sha256].add(d.sku)
            for kind, body, url in (
                ("规格", d.spec, d.spec_page or d.page),
                ("详情", d.detail, d.page),
                ("评价", d.review, d.page),
            ):
                if not body:
                    continue
                identity = hashlib.sha256(
                    (d.sku + "|" + kind + "|" + re.sub(r"\s+", "", body).casefold()).encode()
                ).hexdigest()
                if identity in seen:
                    continue
                seen.add(identity)
                if kind == "评价":
                    for key, t in topics().items():
                        if d.category == t.category and any(word in body for word in t.words):
                            self.index[d.category].append(
                                Entry(d.sku, kind, url, identity, (), (), d.sentiment, key)
                            )
                else:
                    terms, denied = extract(body, d.category)
                    self.index[d.category].append(
                        Entry(
                            d.sku,
                            kind,
                            url,
                            identity,
                            tuple(sorted(terms)),
                            tuple(sorted(denied)),
                            specs=dimensions(body),
                        )
                    )

    def include(self, snapshots):
        """公开页面只用于选题与核对，未经人工确认的标签不能直接承诺商品特性。"""
        seen = set()
        for row in snapshots:
            s = row.source
            if self.skus.setdefault(s.sku, s.category) != s.category:
                continue
            group = self.index[s.category]
            for kind, tags in (("规格", row.spec), ("详情", row.detail)):
                attrs = tuple(t for t in tags if t in feed.ATTRIBUTES.get(s.category, {}))
                if attrs:
                    digest = hashlib.sha256(f"{s.sku}|{kind}|{attrs}".encode()).hexdigest()
                    group.append(
                        Entry(s.sku, kind, s.page, digest, (), (), specs=attrs, automatic=True)
                    )
            for review in row.reviews:
                if review.digest in seen:
                    continue
                seen.add(review.digest)
                for key in review.topics:
                    if key in topics() and topics()[key].category == s.category:
                        group.append(
                            Entry(
                                s.sku,
                                "评价",
                                s.page,
                                review.digest,
                                (),
                                (),
                                review.sentiment,
                                key,
                                automatic=True,
                            )
                        )

    def search(self, category, request, cues, subject=None):
        result = BuyerResearch()
        explicit = set(BINDING.findall(request))
        if len(explicit) == 1 and len(re.findall(r"本品\s*(?i:sku)", request)) != 1:
            explicit.add("")
        photos = (
            self.photos.get(fingerprint(subject), set())
            if subject is not None and self.photos
            else set()
        )
        keys = explicit | photos
        matched = next(iter(keys)) if len(keys) == 1 else None
        if matched and self.skus.get(matched) == category:
            result.binding = "底图精确匹配" if photos else "明确指定 SKU"
        else:
            matched = None
            if keys:
                result.note = "商品标识无法唯一核对，未采用外部规格。"
        records = self.index.get(category, [])
        terms = set()
        denied = set()
        for e in records:
            if e.sku == matched and e.kind != "评价":
                terms.update(e.terms)
                denied.update(e.denied)
        result.conflicts = sorted((terms | set(cues)) & denied)
        result.facts = sorted(terms - denied)
        cues = set(cues).union(result.facts) - denied

        def rank(e):
            t = topics().get(e.topic)
            related = bool(cues.intersection(t.facts if t else e.terms))
            match = sum(word in request for word in t.words) if t else 0
            return (e.sku == matched, related, match, len(e.terms), e.sentiment == "negative")

        ordered = sorted(records, key=rank, reverse=True)
        # 同一评价可触及多个主题，保留与本轮最相关的一项。先覆盖不同问题，再补同类证据。
        unique = {}
        for e in ordered:
            if e.kind == "评价":
                unique.setdefault(e.identity, e)
        choices = list(unique.values())
        selected = []
        for e in choices:
            if not any(
                (a.topic, a.sku == matched) == (e.topic, e.sku == matched) for a in selected
            ):
                selected.append(e)
        selected = (selected + [e for e in choices if e not in selected])[:4]
        for kind in ("规格", "详情"):
            selected.extend(
                [
                    e
                    for e in ordered
                    if e.kind == kind
                    and (e.sku == matched or cues.intersection(e.terms) or e.automatic)
                ][:3]
            )
        used = set()
        for e in selected:
            if e.identity in used:
                continue
            used.add(e.identity)
            exact = e.sku == matched
            scope = "本品" if exact else "同类"
            result.sources.append(
                SourceHit(
                    source_id=e.identity[:16],
                    kind=e.kind,
                    page=e.page,
                    scope=scope,
                    sentiment=e.sentiment,
                    topic=e.topic,
                    specs=list(e.specs) if exact else [],
                    automatic=e.automatic,
                    concern=topics()[e.topic].concern if e.topic else "",
                    terms=[t for t in e.terms if t in cues],
                )
            )
            if not e.topic or result.angle:
                continue
            t = topics()[e.topic]
            basis = next((f for f in t.facts if f in cues), "")
            if not basis:
                continue
            result.angle = e.topic
            result.basis = basis
            result.motive = t.motive
            result.concern = t.concern
        if result.conflicts:
            result.note = "规格存在矛盾，冲突特征不用于自动文案。"
        elif not result.note and not result.angle:
            result.note = (
                "评价缺少对应的本品证据，仅供核对。"
                if any(e.topic for e in selected)
                else "未检索到匹配的评价。"
            )
        return result


def documents(path):
    with path.open(encoding="utf8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                yield Document.model_validate(json.loads(line))
            except ValueError:
                raise ValueError(f"{path.name} 第 {number} 行资料无效") from None


@lru_cache(maxsize=2)
def _index(revision):
    db = Knowledge(d for p in (SOURCES, EXTRA) if p.is_file() for d in documents(p))
    try:
        db.include(feed.current().values())
    except (ValueError, OSError):
        pass
    return db


def knowledge():
    return _index(feed.signature())


def research(category, request, cues, subject):
    with stage("retrieval.product_evidence") as span:
        try:
            r = knowledge().search(category, request, cues, subject)
        except (OSError, ValueError):
            return BuyerResearch(note="本地商品证据库不可用，已保留底图策划。")
        span.set_attribute("mopian.product_facts", len(r.facts))
        span.set_attribute("mopian.review_hits", sum(e.kind == "评价" for e in r.sources))
        span.set_attribute("mopian.review_applied", bool(r.angle))
        return r
