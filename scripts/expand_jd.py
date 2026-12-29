"""读取按品类整理的京东候选编号，复核公开商品页，按目标总数增量补库。"""

import argparse
import json
import re
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import zip_longest
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from app.domain.catalog.catalog import FileRejected
from app.domain.catalog.discovery import QUERIES, Offer
from app.domain.retrieval.references import category_for
from app.infrastructure.commerce.category_search import ACCESSORY
from app.infrastructure.commerce.public_catalog import PublicCatalog
from app.infrastructure.persistence.mysql_catalog import (
    catalog_state,
    connect,
    fetch_photos,
    known_products,
    save,
)


def candidates(paths):
    by_category = defaultdict(list)
    seen = set()
    for path in paths:
        if path.stat().st_size > 1_000_000:
            raise ValueError("单份候选清单超过 1 MB")
        data = json.loads(path.read_text("utf-8"))
        for category, codes in data.items():
            if category not in QUERIES or not isinstance(codes, list):
                raise ValueError("候选品类或编号格式错误")
            for code in codes:
                if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9_-]{5,80}", code):
                    raise ValueError("无效商品编号")
                if code not in seen:
                    seen.add(code)
                    by_category[category].append(
                        (category, f"https://item.jd.com/product/{code}.html")
                    )
    for group in zip_longest(*by_category.values()):
        yield from (row for row in group if row)


class PhotoReader(PublicCatalog):
    """同一 CDN 串行执行检查与限速，不同 CDN 可重叠等待。"""

    def __init__(self):
        super().__init__()
        self.locks = defaultdict(Lock)

    def photo_bytes(self, platform, url):
        with self.locks[urlsplit(url).hostname]:
            return super().photo_bytes(platform, url)


def expand(db, paths, target):
    known = known_products(db)
    total, mains = catalog_state(db)
    counts = Counter()
    inflight = deque()

    def commit_one():
        nonlocal total
        offer, task = inflight.popleft()
        photos, errors = task.result()
        counts["photo_errors"] += len(errors)
        primary = next((item for item in photos if item.role == "main"), None)
        if not primary or primary.digest in mains:
            counts["missing_or_shared_main"] += 1
            return
        with db.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM products")
            total = cur.fetchone()["n"]
        if total >= target:
            return
        p = offer.product
        save(db, offer, photos)
        mains.add(primary.digest)
        total += 1
        counts["saved"] += 1
        print(total, p.key, p.category, len(photos), flush=True)

    with (
        closing(PublicCatalog()) as pages,
        closing(PhotoReader()) as photos,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        for category, url in candidates(paths):
            if len(inflight) >= 5:
                commit_one()
            if total >= target:
                break
            if url in known:
                counts["known_url"] += 1
                continue
            try:
                page = pages.page(url)
                record = page.record("", 1, 2, approved=False)
                if record.key in known:
                    counts["known_id"] += 1
                    continue
                if (
                    not record.main_images
                    or ACCESSORY.search(record.title)
                    or category_for(record.title, record.category) != category
                ):
                    counts["mismatch"] += 1
                    continue
                known.add(record.key)
                extra = page.extra()
                offer = Offer(
                    record.model_copy(update={"category": category}),
                    extra["description"],
                    partial(photos.photo, "jd"),
                    "品类目录",
                    page.note,
                    extra["price"],
                    extra["currency"],
                )
                inflight.append((offer, pool.submit(fetch_photos, record, photos)))
            except FileRejected as exc:
                counts[str(exc)] += 1
                if "item.jd.com" in pages.stopped or str(exc) == "robots_denied":
                    break
        while inflight and total < target:
            commit_one()
    print(json.dumps(counts, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    with connect() as db:
        expand(db, args.files, args.target)


if __name__ == "__main__":
    main()
