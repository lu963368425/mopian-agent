"""Collect secondary images of known brand listings for internal design analysis."""

import hashlib
import re
from contextlib import closing

from app.infrastructure.commerce.public_catalog import MAX_BYTES, FileRejected, PublicCatalog
from app.infrastructure.commerce.shops import STORES, shop_image
from eval.suite import ROOT, SNAP, SQLiteVectorIndex, digest, read, save

CACHE = ROOT / ".cache/design21"


def candidates():
    with SQLiteVectorIndex(SNAP).connect() as db:
        catalog = {
            url: (key, category)
            for key, category, url in db.execute(
                "select 'brand:'||listing_id,category,source from catalog_products where platform='brand'"
            )
        }
    result = {}
    for path in sorted((ROOT / ".cache/brand-collections").glob("*.json")):
        brand = path.stem.split("_")[0]
        for item in read(path)["products"]:
            page = f"https://{STORES[brand]}/products/{item['handle']}"
            if page not in catalog:
                continue
            key, category = catalog[page]
            photos = {}
            for i, img in enumerate(item.get("images", [])[1:]):
                url = shop_image(img.get("src"))
                if not url:
                    continue
                desc = (str(img.get("alt")) + " " + url).lower()
                score = 5 * bool(
                    re.search(
                        "lifestyle|in.use|model|campaign|banner|feature|on.figure|hero|editorial|action|detail|texture",
                        desc,
                    )
                )
                score -= 10 * bool(
                    re.search("swatch|chart|size.guide|ingredients|packshot|white.back", desc)
                )
                photos[url] = score - abs(3 - i) * 0.08
            for rank, url in enumerate(
                sorted(photos, key=photos.get, reverse=True)[
                    : 4 if category in ("彩妆", "音箱", "入耳式耳机") else 2
                ]
            ):
                token = hashlib.sha256(url.encode()).hexdigest()
                result.setdefault(
                    token,
                    {"key": key, "page": page, "category": category, "url": url, "rank": rank},
                )
    return sorted(result.items(), key=lambda x: (x[1]["rank"], x[0]))


def collect(limit=325):
    CACHE.mkdir(parents=True, exist_ok=True)
    with closing(PublicCatalog(budget=720)) as client:
        for i, (token, data) in enumerate(candidates()[:limit]):
            path = CACHE / token
            meta = path.with_suffix(".json")
            if meta.exists() and path.exists() and read(meta)["sha"] == digest(path):
                continue
            try:
                raw, _ = client._read(data["url"], MAX_BYTES)
            except FileRejected as exc:
                print(i, str(exc), flush=True)
                if client.stopped:
                    break
                continue
            path.write_bytes(raw)
            save(meta, {**data, "sha": digest(path)})
            if i % 10 == 0:
                print(i, len(raw), flush=True)


if __name__ == "__main__":
    collect()
