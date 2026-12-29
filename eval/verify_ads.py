"""只读核验本机商品目录、编辑摘句和测试集隔离。不访问品牌站点。"""

import hashlib
from collections import Counter

from app.application.retrieval.ad_cases import library
from app.infrastructure.commerce.shops import COLLECTIONS, STORES, text_only

from .blind import load_blind
from .suite import ROOT, load_cases, read


def verify(folder):
    seen = set()
    selected = library()
    held = {row["key"] for row in load_cases() + load_blind()}
    if held.intersection(c.source for c in selected):
        raise ValueError("广告案例含评测商品")
    products = {c.source: c for c in selected if c.source.startswith("brand:")}
    for category, shops in COLLECTIONS.items():
        for brand, slug in shops:
            path = folder / f"{brand}_{slug}.json"
            if not path.is_file():
                continue
            for product in read(path)["products"]:
                case = products.get(f"brand:{product['id']}")
                if not case or (case.category, case.brand) != (category, brand):
                    continue
                passage = text_only(product["body_html"], 5000)
                if (
                    case.page != f"https://{STORES[brand]}/products/{product['handle']}"
                    or case.excerpt not in passage
                    or case.digest != hashlib.sha256(passage.encode()).hexdigest()
                ):
                    raise ValueError(f"{case.id} 商品页、摘句或正文指纹发生变化")
                seen.add(case.id)
    if len(seen) != len(products):
        raise ValueError(
            "缺少商品目录快照 " + " ".join(c.id for c in products.values() if c.id not in seen)
        )
    for case in selected:
        if case.id in seen:
            continue
        if (
            not case.source.startswith("editorial:")
            or case.digest != hashlib.sha256(case.excerpt.encode()).hexdigest()
        ):
            raise ValueError(f"{case.id} 编辑摘句无法核对")
    return {
        "brand_snapshot_matches": len(seen),
        "editorial_excerpt_hashes": len(selected) - len(seen),
        "categories": len(Counter(c.category for c in selected)),
        "brands": len(Counter(c.brand for c in selected)),
        "held_skus": len(held),
    }


if __name__ == "__main__":
    print(verify(ROOT / ".cache/brand-collections"))
