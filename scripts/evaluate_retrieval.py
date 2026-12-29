"""Offline evaluation using the real ProductTurn retrieval tools and a read-only catalog export.

Run: python -m scripts.evaluate_retrieval runtime/catalog-preview-03 runtime/retrieval-check
No generation, native tool selection or remote services are used. Exclusions are evaluation-only.
"""

import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from app.application.retrieval.library import VisualLibrary
from app.application.tools.product_tools import ProductTools
from app.application.workflows.activity import RunTrace
from app.application.workflows.turn import ProductTurn
from app.composition import Studio
from app.domain.catalog.catalog import ProductRecord
from app.infrastructure.config import ROOT, Settings
from app.infrastructure.embedding.visual_encoder import VISION, VisualEncoder
from app.infrastructure.persistence.mysql_sync import VERSION
from app.infrastructure.vector.semantic_index import SemanticIndex
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.local import decode

PROMPT = "仅在本地双库检索相似商品和设计参考图，各取前 5 个，不生成套图。"
SEED = "mopian-eval-v1/"
# One-based positions fixed by looking at the query photos before examining any hits.
SHOWCASE = dict(
    zip(
        [
            "充电器",
            "充电宝",
            "入耳式耳机",
            "唇妆",
            "头戴式耳机",
            "彩妆",
            "手提包",
            "手机壳",
            "手表",
            "护肤品",
            "水瓶",
            "游戏耳机",
            "背包",
            "运动裤",
            "运动鞋",
            "键盘",
            "随行杯",
            "音箱",
            "香水",
            "鼠标",
        ],
        [1, 3, 2, 1, 1, 4, 2, 2, 2, 4, 2, 2, 1, 2, 1, 3, 3, 1, 1, 5],
        strict=True,
    )
)


# Conservative, catalog-specific alias rules. They are applied only to exclusions,
# never to the query, category, embedding, threshold or sort order.
FAMILIES = (
    r"jbudsluxanc|jbudspartypor|jlabstudiowireless|jblflip5|g102有线|g304无线",
    r"whch720n|whch520|wh1000xm5|mt6pro|freebuds6i",
    r"earldomwirelessearbudsbluetooth[56]\dheadphoneswith48h",
    r"flowstatespringbottle|quencherprotourflipstrawtumbler|f91w",
    r"truematchsuperblendablefoundation|小蜜罐保湿面霜60ml",
    r"quencherh2[0o]flowstatetumbler|iceflowflipstrawtumbler",
    r"倍思卡片磁吸充电宝3c认证27w|烈艳蓝金|ziptopshopbag|treerunner(?:nz)?|treeglider",
    r"keychronq19he|tcju|synik\d+",
)


def title_key(p):
    text = re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", p.title).casefold())
    text = (
        text.replace("flowstatetm", "flowstate")
        .replace("springwaterbottle", "springbottle")
        .replace("h2oflowstate", "h20flowstate")
    )
    if p.brand.upper() == "ZORFIN" and "26l" in text:
        return "family:zorfin26l"
    if re.search("bosequietcomfort(?:bluetooth)?headphones", text):
        return "family:bosequietcomfort"
    for expr in FAMILIES:
        if match := re.search(expr, text):
            return "family:" + match.group()
    return text


def photo_key(jpeg):
    with Image.open(io.BytesIO(jpeg)) as im:
        return (
            im.width / im.height,
            np.array(im.convert("RGB").resize((32, 32), Image.Resampling.BOX), dtype=np.int16),
        )


def near(a, b):
    if abs(np.log(a[0] / b[0])) > np.log(1.06):
        return False
    delta = np.abs(a[1] - b[1])
    if delta.mean() <= 5 and (delta > 24).mean() < 0.04:
        return True
    if a[1].ndim == 3:
        x, y = (t[1].mean(axis=2).ravel() for t in (a, b))
        x -= x.mean()
        y -= y.mean()
        return x @ y > 0.985 * np.linalg.norm(x) * np.linalg.norm(y)
    return False


class Holdout:
    """Keep cosine order and thresholds, discard shared sources and refill from later ranks."""

    def __init__(self, index, products):
        self.source = index
        self.products = products
        self.ids = defaultdict(set)
        self.origins = defaultdict(set)
        self.files = defaultdict(set)
        self.features = {}
        self.candidates = defaultdict(list)
        self.names = {k: title_key(p) for k, p in products.items()}
        with index.connect() as db:
            for ident, key, role, digest in db.execute(
                "SELECT asset_id,product_key,role,digest FROM mysql_image_sync "
                "WHERE version=? AND state!='filtered' ORDER BY product_key,digest",
                (VERSION,),
            ):
                self.origins[ident].add(key)
                self.files[ident].add(digest)
                self.ids[key].add(ident)
            for ident, k, c, space, jpeg, sig, ratio in db.execute(
                "SELECT m.id,m.product_id,m.category,m.space,m.jpeg,q.signature,q.ratio FROM media m "
                "JOIN market_media q ON m.id=q.id WHERE m.demo=0 ORDER BY m.category,m.product_id,m.id"
            ):
                if k not in self.origins[ident] or k not in products:
                    raise ValueError("商品快照与向量来源不一致")
                self.features[ident] = (
                    (ratio, np.frombuffer(sig, dtype="uint8").astype(np.int16)),
                    photo_key(jpeg),
                )
                if space == "subject":
                    for ref in sorted(products[k].main_images):
                        d = Path(ref).stem
                        if d in self.files[ident]:
                            self.candidates[c].append((k, d, ident, ref))
                            break
        self.size = index.counts()
        if sum(self.size.values()) != len(self.features) + self.demo_count():
            raise ValueError("请使用与商品快照对应的向量库")

    def demo_count(self):
        with self.source.connect() as db:
            return db.execute("SELECT count(*) FROM media WHERE demo=1").fetchone()[0]

    def samples(self):
        used = set()
        for c, items in sorted(self.candidates.items()):
            ordered = sorted(
                items, key=lambda t: hashlib.sha256((SEED + t[0]).encode()).hexdigest()
            )
            n = 0
            for key, digest, asset, ref in ordered:
                if used & self.origins[asset]:
                    continue
                used.update(self.origins[asset])
                n += 1
                yield c, n, key, digest, asset, ref
                if n == 5:
                    break
            if n != 5:
                raise ValueError(f"{c} 样本不足")

    def counts(self):
        return self.size

    def begin(self, key):
        # All aliases, main images, detail images and crops attached to this query.
        self.excluded = {k for k, v in self.names.items() if v == self.names[key]}
        shared = {
            k for a in self.ids[key] if a.startswith("market:subject:") for k in self.origins[a]
        }
        families = {self.names[k] for k in shared}
        self.excluded.update(k for k, v in self.names.items() if v in families)
        self.seen = {i for k in self.excluded for i in self.ids[k]}
        self.digests = {
            Path(s).stem
            for k in self.excluded
            for s in self.products[k].main_images + self.products[k].detail_images
        }
        self.digests.update(d for i in self.seen for d in self.files[i])
        self.logs = {}

    def duplicate(self, i, seen, files):
        return (
            i in seen
            or bool(self.files[i] & files)
            or any(
                near(a, b)
                for j in seen
                for a, b in zip(self.features[i], self.features[j], strict=True)
            )
        )

    def prepare_query(self, *args):
        if isinstance(self.source, SemanticIndex):

            def allowed(i):
                return not (
                    self.origins[i] & self.excluded or self.duplicate(i, self.seen, self.digests)
                )

            return self.source.prepare_query(*args, eligible=allowed)
        return None

    def search(
        self, space, vectors, category, limit, minimum, *, same_category=False, context=None
    ):
        if space == "subject" and VISION not in vectors:
            raise RuntimeError("Apple Vision 不可用")
        if space == "subject":
            self.subject_vectors = vectors
        depth = limit + 8
        while True:
            raw = self.source.search(
                space,
                vectors,
                category,
                depth,
                minimum,
                same_category=same_category,
                **({"context": context} if context is not None else {}),
            )
            seen = self.seen.copy()
            files = self.digests.copy()
            products = set()
            names = set()
            kept = []
            log = {
                "category": category,
                "minimum": None if context else minimum,
                "top_k": limit,
                "same_category": same_category,
                "ranks": [],
                "excluded": [],
            }
            for rank, hit in enumerate(raw, 1):
                i = hit.asset.asset_id
                keys = self.origins[i]
                labels = {self.names[k] for k in keys}
                if not keys or hit.asset.demo or hit.asset.product_id not in keys:
                    raise RuntimeError("索引与快照不匹配")
                if keys & self.excluded:
                    reason = "query"
                elif self.duplicate(i, seen, files):
                    reason = "image"
                elif keys & products or labels & names:
                    reason = "product"
                else:
                    seen.add(i)
                    files.update(self.files[i])
                    products.update(keys)
                    names.update(labels)
                    kept.append(hit)
                    log["ranks"].append(rank)
                    if len(kept) == limit:
                        break
                    continue
                log["excluded"].append([rank, reason, i])
            if len(kept) == limit or len(raw) < depth or depth >= self.size[space]:
                self.seen = seen
                self.digests = files
                self.logs[space] = log
                return kept
            depth *= 2


def describe(h):
    if h.asset.space == "subject" and not h.encoder.endswith(VISION):
        raise ValueError("检索编码器与入库不一致")
    return {
        "asset": h.asset.asset_id,
        "key": h.asset.product_id,
        "category": h.asset.category,
        "score": round(h.score, 7),
        "encoder": h.encoder,
        "clip_cosine": h.clip_cosine,
        "design_quality": h.design_quality,
    }


def run(studio, library, path, sample, work):
    category, n, key, digest, asset, ref = sample
    data = (path / ref).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("源图校验失败")
    trace = RunTrace(None)
    library.begin(key)
    turn = ProductTurn(
        studio, trace, [], PROMPT, decode(data), None, studio.registry.resolve("local"), True
    )
    assert turn.read_only and not turn.sources and not turn.cfg.chat_model and turn.hybrid
    turn.folder = work
    tools = ProductTools(turn)
    record = {
        "category": category,
        "n": n,
        "query": key,
        "ref": ref,
        "query_asset": asset,
        "review": n == SHOWCASE.get(category, 1),
        "subject": [],
        "design": [],
    }
    for name in ("inspect_product", "search_subjects", "search_designs"):
        args = tools.validate(name, {} if name == "inspect_product" else {"top_k": 5})
        with trace.call(name, name) as event:
            obs = turn.execute(name, args, event)
        if event["status"] != "done":
            raise RuntimeError(event["detail"])
        turn.observations.append({"tool": name, "result": obs})
    record["profile"] = turn.observations[0]["result"]
    record["tools"] = library.logs
    for h in turn.hits:
        space = h.asset.space
        record[space].append(describe(h))
    for space in ["subject", "design"]:
        assert len(record[space]) == len(library.logs[space]["ranks"])
    if isinstance(library.source, SemanticIndex):
        if not turn.semantic_query or any(h.clip_cosine is None for h in turn.hits):
            raise RuntimeError("本轮没有使用语义检索")
        if any(not 0 < (h["design_quality"] or 0) <= 1 for h in record["design"]):
            raise RuntimeError("本轮设计质量分无效")
        return record
    # Isolate the impact of gating, preserving the same freshly extracted embedding.
    cfg = record["tools"]["subject"]
    if cfg["category"]:
        library.begin(key)
        record["unrestricted"] = [
            describe(h)
            for h in library.search(
                "subject", library.subject_vectors, "", cfg["top_k"], cfg["minimum"]
            )
        ]
        record["tools"]["unrestricted"] = library.logs["subject"]
    else:
        record["unrestricted"] = record["subject"]
        record["tools"]["unrestricted"] = cfg
    return record


def evaluate(path, folder, baseline=None):
    products = {
        p.key: p
        for p in map(
            ProductRecord.model_validate_json,
            (path / "products.jsonl").read_text(encoding="utf8").splitlines(),
        )
    }
    data = ROOT / "runtime"
    index = SemanticIndex(data, data / "models/clip-b32") if baseline else SQLiteVectorIndex(data)
    holdout = Holdout(index, products)
    samples = list(holdout.samples())
    samples.sort(key=lambda s: s[1] != SHOWCASE.get(s[0], 1))
    if baseline:
        before = [json.loads(line) for line in baseline.read_text().splitlines()]
        fixed = [
            (r["category"], r["n"], r["query"], Path(r["ref"]).stem, r["query_asset"], r["ref"])
            for r in before
        ]
        if samples != fixed or any(
            r["review"] != (s[1] == SHOWCASE.get(s[0], 1))
            for s, r in zip(samples, before, strict=True)
        ):
            raise ValueError("评测样本与基线不一致")
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    with (
        TemporaryDirectory(prefix="mopian-eval-") as scratch,
        (folder / "results.jsonl").open("x", encoding="utf8") as fp,
    ):
        studio = Studio(
            Settings(data=Path(scratch)),
            library=VisualLibrary(holdout, VisualEncoder(ROOT / "runtime/vision")),
        )
        for i, s in enumerate(samples, 1):
            with TemporaryDirectory(dir=scratch) as work:
                row = run(studio, holdout, path, s, Path(work))
            print(json.dumps(row, ensure_ascii=False), file=fp, flush=True)
            results.append(row)
            print(
                i,
                s[0],
                s[1],
                row["profile"]["品类"],
                *[
                    f"{len(row[t])}/{sum(h['category'] == s[0] for h in row[t])}"
                    for t in ("subject", "design")
                ],
                flush=True,
            )
    for t in ("subject", "design") if baseline else ("subject", "design", "unrestricted"):
        print(
            t,
            sum(len(r[t]) for r in results),
            sum(h["category"] == r["category"] for r in results for h in r[t]),
            Counter(e[1] for r in results for e in r["tools"][t]["excluded"]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, help="固定上一轮 results.jsonl 样本，启用语义检索")
    args = parser.parse_args()
    evaluate(args.snapshot, args.output, args.compare)
