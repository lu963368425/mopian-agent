"""离线提取获授权页面的商品资料草稿，或校验已审核的 JSONL。绝不直接发布网页内容。"""

import argparse
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

from app.application.retrieval.product_knowledge import (
    SOURCES,
    Knowledge,
    documents,
    fingerprint,
)


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reading = False
        self.items = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.reading = (dict(attrs).get("type") or "").split(";")[
                0
            ].lower() == "application/ld+json"

    def handle_endtag(self, tag):
        if tag == "script":
            self.reading = False

    def handle_data(self, data):
        if self.reading:
            try:
                self.add(json.loads(data))
            except json.JSONDecodeError:
                return

    def add(self, value):
        if isinstance(value, list):
            for item in value:
                self.add(item)
        if isinstance(value, dict):
            self.add(value.get("@graph"))
            if value.get("@type") == "Product":
                self.items.append(value)


def items(value):
    return [s for s in (value if isinstance(value, list) else [value]) if isinstance(s, dict)]


def cleaned(value):
    s = re.sub(r"<[^>]*>", " ", str(value or ""))
    return " ".join(re.sub(r"https?://\S+|\S+@\S+|(?<!\d)\+?[\d -]{8,}\d(?!\d)", "", s).split())


def draft(html, sku, category, page):
    parser = Page()
    parser.feed(html)
    records = [p for p in parser.items if str(p.get("sku", "")) == sku.rsplit(":", 1)[-1]]
    if len(records) != 1:
        raise ValueError("无法唯一匹配页面中的 SKU")
    product = records[0]
    base = {"sku": sku, "category": category, "page": page, "approved": False}
    spec = "；".join(
        f"{cleaned(v['name'])} {cleaned(v['value'])}"
        for v in items(product.get("additionalProperty"))
        if v.get("name") and v.get("value") is not None
    )
    detail = cleaned(product.get("description"))
    if spec or detail:
        yield {**base, "spec": spec, "detail": detail}
    for review in items(product.get("review")):
        text = cleaned(review.get("reviewBody"))
        about = review.get("itemReviewed")
        if about and (not isinstance(about, dict) or about.get("sku") != product["sku"]):
            continue
        if review.get("@type") == "Review" and text:
            yield {**base, "review": text}


def check(path):
    docs = list(documents(path))
    if not docs:
        raise ValueError("清单为空")
    db = Knowledge(docs)
    if path.resolve() != SOURCES.resolve():
        Knowledge([*documents(SOURCES), *docs])
    hits = {e.identity: e for values in db.index.values() for e in values}
    return {
        "documents": len(docs),
        "products": len(db.skus),
        "categories": len(db.index),
        "indexed_reviews": sum(e.kind == "评价" for e in hits.values()),
        "specs": sum(e.kind == "规格" for e in hits.values()),
        "details": sum(e.kind == "详情" for e in hits.values()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("check")
    validate.add_argument("file", type=Path, nargs="?", default=SOURCES)
    photo = sub.add_parser("fingerprint")
    photo.add_argument("cutout", type=Path)
    page = sub.add_parser("draft")
    page.add_argument("html", type=Path)
    for flag in ("page", "category", "sku"):
        page.add_argument("--" + flag, required=True)
    args = cli.parse_args()
    if args.command == "check":
        print(json.dumps(check(args.file)))
    elif args.command == "fingerprint":
        with Image.open(args.cutout) as pic:
            print(fingerprint(pic))
    else:
        if args.html.stat().st_size > 8 * 1024 * 1024:
            cli.error("归档页面过大")
        for row in draft(args.html.read_text("utf8"), args.sku, args.category, args.page):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
