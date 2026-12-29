"""只在调用方给出的会话片段内排序。缓存不含可跨会话搜索的语料。"""

import hashlib
import re
import time
from collections import OrderedDict
from threading import Lock

import numpy as np

CONCEPTS = (
    ("色调", "配色", "颜色", "色彩", "色温"),
    ("主标题", "大字", "标题", "标语"),
    ("包装", "外盒", "盒身", "袋身"),
    ("文案", "措辞", "话术", "配文"),
    ("赠礼", "礼物", "送礼", "送人"),
    ("特写", "细节", "局部"),
    ("通勤", "上班", "办公室", "工位"),
    ("构图", "布局", "排版", "版式"),
    ("光线", "光影", "布光", "采光"),
)
FILLER = re.compile(r"之前|当时|刚才|前面|咱们|我们|请问|帮我|一下|那个|能否|看看|一张|按原来")


def terms(text):
    clean = FILLER.sub("", text.lower())
    grams = set(re.findall(r"(?=([\w]{2}))", clean))
    return grams | {group[0] for group in CONCEPTS if any(w in clean for w in group)}


class HistoryIndex:
    """按内容哈希复用已计算的向量，原文只在当前任务内存活。"""

    def __init__(self, factory=None):
        self.factory = factory
        self.encoder = None
        self.cache = OrderedDict()
        self.lock = Lock()
        self.retry_at = 0

    def _vectors(self, texts):
        keys = [hashlib.sha256(s.encode()).digest() for s in texts]
        with self.lock:
            if time.monotonic() < self.retry_at:
                return None
            try:
                if self.encoder is None:
                    self.encoder = self.factory()
                missing = {k: s for k, s in zip(keys, texts) if k not in self.cache}
                if missing:
                    encoded = self.encoder.encode(list(missing.values()))
                    for k, row in zip(missing, encoded, strict=True):
                        self.cache[k] = row.copy()
                rows = [self.cache[k] for k in keys]
                for k in keys:
                    self.cache.move_to_end(k)
                while len(self.cache) > 1024:
                    self.cache.popitem(last=False)
                return np.stack(rows)
            except Exception:  # noqa: BLE001 - 模型文件缺失、推理服务离线时不阻塞对话
                self.retry_at = time.monotonic() + 60
                return None

    def rank(self, query, passages):
        if not query or not passages:
            return [], "none"
        words = terms(query)
        matches = []
        for order, passage in enumerate(dict.fromkeys(passages)):
            grams = terms(passage)
            score = len(grams & words) / max(1, (len(grams) * len(words)) ** 0.5)
            matches.append((score, order, passage))
        # 大会话分层取样，保留字面关联、早期背景与最近讨论，限制一次编码量。
        if len(matches) > 96:
            matches = sorted(set(sorted(matches, reverse=True)[:48] + matches[:24] + matches[-24:]))
        vectors = None
        if self.factory:
            vectors = self._vectors([query[:240], *(m[2] for m in matches)])
        if vectors is None:
            return [s for score, _, s in sorted(matches, reverse=True) if score > 0][:3], "lexical"
        scores = vectors[1:] @ vectors[0]
        hits = sorted(
            (float(sim) + lex * 0.65, age, passage)
            for sim, (lex, age, passage) in zip(scores, matches)
            if lex or sim >= 0.55
        )
        return [p for _, _, p in hits[::-1][:3]], "bge"
