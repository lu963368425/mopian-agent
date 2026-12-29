"""持续更新公开商品资料。只保留受控字段，按 SKU 替换，失败保留上次成功快照。"""

import argparse
import fcntl
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

from app.application.retrieval.feed import LIVE, SEED, Snapshot, labels, load, manifest, mention
from app.domain.catalog.catalog import FileRejected
from app.infrastructure.commerce.public_catalog import PAGE_LIMIT, PublicCatalog, html_text
from scripts.product_knowledge import Page, items


def target(source, html):
    script = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.DOTALL)
    if not script:
        raise FileRejected("no_product")
    state = json.loads(script[1])
    found = []

    def walk(value):
        if isinstance(value, list):
            for item in value:
                walk(item)
        if isinstance(value, dict):
            item = value.get("item")
            if str(value.get("tcin")) == source.sku.split(":")[1] and isinstance(item, dict):
                description = item.get("product_description")
                if isinstance(description, dict) and description not in found:
                    found.append(description)
            for v in value.values():
                walk(v)

    walk(state)
    if len(found) != 1:
        raise FileRejected("sku_missing_or_ambiguous")
    d = found[0]
    return {
        "additionalProperty": {"value": d.get("bullet_descriptions", [])},
        "description": str(d.get("downstream_description", "")) + str(d.get("soft_bullets", "")),
    }


def project(source, html, now):
    parser = Page()
    parser.feed(html)
    sku = source.sku.split(":")[-1]
    products = [p for p in parser.items if str(p.get("sku", "")) == sku]
    if not products and source.page.startswith("https://www.target.com/"):
        products = [target(source, html)]
    if len(products) != 1:
        raise FileRejected("sku_missing_or_ambiguous")
    p = products[0]
    spec = labels(
        source.category,
        " ".join(str(v.get("value", "")) for v in items(p.get("additionalProperty"))),
    )
    detail = labels(source.category, str(p.get("description", "")))
    reviews = {}
    for row in items(p.get("review")):
        about = row.get("itemReviewed")
        if row.get("@type") != "Review" or (
            about is not None and (not isinstance(about, dict) or str(about.get("sku")) != sku)
        ):
            continue
        rating = row.get("reviewRating")
        stars = (
            rating.get("ratingValue")
            if isinstance(rating, dict) and str(rating.get("bestRating", 5)) == "5"
            else None
        )
        r = mention(source.category, row.get("reviewBody"), stars)
        if r:
            reviews[r.digest] = r
    if not (spec or detail or reviews):
        raise FileRejected("empty")
    return Snapshot(
        source=source, captured=now, spec=spec, detail=detail, reviews=list(reviews.values())[:100]
    )


def save(dest, data):
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, encoding="utf8", delete=False) as f:
        json.dump([data[k].model_dump() for k in sorted(data)], f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, dest)


def collect(reader, sources, dest, now, interval=86400, *, seed=SEED):
    entries = load(seed, sources)
    entries.update(load(dest, sources))
    changes = Counter()
    failed = {}
    for key, source in sources.items():
        previous = entries.get(key)
        if previous and 0 <= now - previous.captured < interval:
            changes["skipped"] += 1
            continue
        try:
            raw, enc = reader._read(source.page, PAGE_LIMIT)
            new = project(source, html_text(raw, enc), now)
        except (FileRejected, ValueError, RecursionError, TypeError, OverflowError) as exc:
            failed[key] = str(exc)[:48] if isinstance(exc, FileRejected) else "invalid_schema"
            continue
        if previous:
            # 商品页常常仅嵌入最近几条评价，保留以前的去重摘要，以最近一百条为限。
            by_id = {r.digest: r for r in [*new.reviews, *previous.reviews]}
            new.reviews = list(by_id.values())[:100]
        unchanged = previous and previous.model_copy(update={"captured": now}) == new
        changes["unchanged" if unchanged else "updated"] += 1
        entries[key] = new
        save(dest, entries)
    unique = {r.digest: r for s in entries.values() for r in s.reviews}
    return {
        **changes,
        "failed": failed,
        "products": len(entries),
        "specs": sum(bool(e.spec) for e in entries.values()),
        "details": sum(bool(e.detail) for e in entries.values()),
        "reviews": len(unique),
        "with_topics": sum(bool(r.topics) for r in unique.values()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--watch", action="store_true")
    cli.add_argument("--hours", type=int, default=24, choices=range(6, 169), metavar="6..168")
    cli.add_argument("--extend-seed", action="store_true", help="仅采集新增来源")
    cli.add_argument("--seed", action="store_true", help="首次建立离线种子，不覆盖现有文件")
    args = cli.parse_args()
    if args.extend_seed:
        args.seed = True
    if args.seed and args.watch:
        cli.error("种子只允许一次采集")
    dest = SEED if args.seed else LIVE
    root = Path(__file__).resolve().parents[1] / ".cache"
    root.mkdir(exist_ok=True)
    with (root / "product_feed.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.seed and SEED.exists() and not args.extend_seed:
            cli.error("已有离线种子")
        while True:
            reader = PublicCatalog(budget=900)
            try:
                summary = collect(
                    reader,
                    manifest(),
                    dest,
                    int(time.time()),
                    10**12 if args.extend_seed else args.hours * 3600,
                )
                print(json.dumps(summary, ensure_ascii=False), flush=True)
            finally:
                reader.close()
            if not args.watch:
                if summary["failed"]:
                    raise SystemExit(1)
                return
            time.sleep(3600 if summary["failed"] else args.hours * 3600)


if __name__ == "__main__":
    main()
