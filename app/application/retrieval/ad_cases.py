"""编辑精选的商品页案例。原文只供本地溯源，外部创作只读独立撰写的技法。"""

import itertools
import json
import re
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from app.application.harness.trace import stage

FILE = Path(__file__).resolve().parents[3] / "knowledge/ad_cases.json"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^AD\d{3,6}$")
    source: str
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    brand: str
    page: str
    category: str
    excerpt: str = Field(min_length=4, max_length=90)
    tags: str
    move: str = Field(pattern=r"^[一-龥，、。]{5,40}$")
    opening: str = Field(pattern=r"^[一-龥，、！？]{3,10}｜[一-龥，、！？]{3,14}$")


def load_cases(path):
    rows = tuple(Case.model_validate(r) for r in json.loads(path.read_text("utf-8")))
    for key in ("id", "source", "page", "digest", "opening"):
        if len({getattr(r, key) for r in rows}) != len(rows):
            raise ValueError("重复广告案例 " + key)
    for r in rows:
        url = urlsplit(r.page)
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise ValueError("案例来源必须为商品页")
    return rows


@cache
def library():
    return load_cases(FILE)


def shingles(s):
    words = re.sub(r"[^一-龥]", "", s)
    return {a + b for a, b in itertools.pairwise(words)}


def retrieve(key, intent, needs="", avoid="", evidence="", limit=2):
    """严格同品类，显式需求高于推断场景。相同品牌的近似角度只保留一条。"""
    with stage("retrieval.ad_copy") as span:
        context = " ".join((intent.audience, intent.pain, intent.emotion, *intent.cues))
        matches = []
        for case in library():
            if case.category != key:
                continue
            tags = case.tags.split()
            if any(t in avoid for t in tags):
                continue
            score = sum(8 * (t in needs) + 3 * (t in context) + 2 * (t in evidence) for t in tags)
            shared = shingles(case.move + case.opening) & shingles(needs + context + evidence)
            matches.append((score + min(5, len(shared)), case))
        hits = []
        for _, case in sorted(matches, key=lambda p: (-p[0], p[1].id)):
            if any(
                other.move == case.move
                or len(set(other.tags.split()) & set(case.tags.split())) >= 3
                for other in hits
            ):
                continue
            hits.append(case)
            if len(hits) == limit:
                break
        span.set_attribute("mopian.ad_hits", len(hits))
        return hits
