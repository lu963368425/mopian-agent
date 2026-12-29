"""仅在预设站点按受限名词搜索。平台链接经规范化、域名与品类复核后才可取图。"""

import json
import re
from functools import partial
from html.parser import HTMLParser
from urllib.parse import quote_plus, urljoin

from app.domain.catalog.catalog import FileRejected
from app.domain.catalog.discovery import QUERIES, Matches, Offer, SearchTerms
from app.infrastructure.commerce.page_archive import ArchiveCatalog
from app.infrastructure.commerce.product_pages import BLOCK, listing
from app.infrastructure.commerce.public_catalog import (
    PAGE_LIMIT,
    PublicCatalog,
    decode_photo,
    html_text,
)
from app.infrastructure.config import ROOT

SEARCH = {
    "taobao": "https://s.taobao.com/search?q=",
    "jd": "https://search.jd.com/Search?keyword=",
    "amazon": "https://www.amazon.com/s?k=",
}
ACCESSORY = re.compile(
    r"替换|耳机套|耳罩配件|保护袋|维修|配件专用|适用于|替换刷头|仅刷头|\breplacement\b|ear pads|ear cushions|case for (?:headphones|earbuds)|headphone stand",
    re.IGNORECASE,
)


class Results(HTMLParser):
    def __init__(self, platform):
        super().__init__()
        self.platform = platform
        self.links = {}
        self.blocked = False

    def add(self, raw):
        if len(self.links) >= 12 or not raw or len(raw) > 4096:
            return
        try:
            entry = listing(urljoin(SEARCH[self.platform], raw))
        except (ValueError, FileRejected):
            return
        if entry.platform == self.platform:
            self.links[entry.code] = entry.url

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if (
            "validatecaptcha" in a.get("action", "").lower()
            or a.get("id", "").lower() == "captchacharacters"
        ):
            self.blocked = True
        if self.platform == "amazon" and a.get("data-component-type") == "s-search-result":
            if re.fullmatch(r"[A-Za-z0-9]{10}", a.get("data-asin", "")):
                self.add("/dp/" + a["data-asin"])
        elif self.platform == "jd" and re.fullmatch(r"\d{5,22}", a.get("data-sku", "")):
            self.add("https://item.jd.com/" + a["data-sku"] + ".html")
        elif tag == "a":
            self.add(a.get("href"))


def search_links(platform, html):
    title = re.search(r"<title\b[^>]*>([^<]{1,500})", html, re.IGNORECASE)
    if title and BLOCK.search(title[1]):
        raise FileRejected("access_challenge")
    parser = Results(platform)
    try:
        parser.feed(html)
        parser.close()
    except (ValueError, AssertionError):
        raise FileRejected("invalid_page") from None
    if parser.blocked:
        raise FileRejected("access_challenge")
    return list(parser.links.values())


def jd_catalog(category, limit=2):
    try:
        rows = json.loads((ROOT / "configs/jd-catalog.json").read_text("utf-8")).get(category, [])
    except (OSError, ValueError, AttributeError):
        return []
    if not isinstance(rows, list):
        return []
    return [
        f"https://item.jd.com/product/{code}.html"
        for code in rows[:limit]
        if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_-]{5,80}", code)
    ]


def original(reader, platform, url):
    data = reader.photo_bytes(platform, url)
    return decode_photo(data), data


class CategorySearch(PublicCatalog):
    def __init__(self, data, *, budget=55, **kwargs):
        super().__init__(budget=budget, **kwargs)
        self.data = data.resolve()

    def _archives(self, platform, category):
        # 平台来自固定枚举，品类已经过短词校验。只读对应的授权归档目录。
        folder = self.data / "approved-pages" / platform / category
        if not folder.is_dir() or folder.resolve() != folder:
            return []
        return sorted(
            p
            for p in folder.iterdir()
            if not p.is_symlink() and p.suffix.lower() in {".webarchive", ".mhtml", ".mht"}
        )[:3]

    def find(self, platform, category, *, include_archives=True, limit=2, exclude=None):
        result = Matches()
        if platform not in SEARCH:
            result.reason = "unknown"
            return result
        if isinstance(category, SearchTerms):
            terms = category
            category = terms.category
        elif category in QUERIES:
            terms = SearchTerms(category=category)
        else:
            return Matches(reason="unknown")
        query = terms.term(platform)
        try:
            raw, enc = self._read(SEARCH[platform] + quote_plus(query), PAGE_LIMIT)
            links = search_links(platform, html_text(raw, enc))
        except FileRejected as exc:
            result.reason = str(exc)
            links = []
        # 增量采集先从候选中排除已知链接，再限制要访问的商品页数。
        candidates = dict.fromkeys(links, "公开搜索")
        if platform == "jd" and (not links or exclude is not None):
            for url in jd_catalog(category, 12 if exclude is not None else limit):
                candidates.setdefault(url, "品类目录")
        rows = [
            (label, url) for url, label in candidates.items() if not exclude or url not in exclude
        ]
        rows = rows[: limit + (3 if exclude is not None else 1)]
        if include_archives:
            rows.extend(("授权归档", path) for path in self._archives(platform, category))
        seen = set()
        for label, address in rows:
            if len(result.offers) >= limit:
                break
            reader = ArchiveCatalog() if label == "授权归档" else self
            try:
                page = reader.page(address)
                record = page.record("", 1, 2, approved=False)
                if (
                    record.platform != platform
                    or record.key in seen
                    or (exclude is not None and record.key in exclude)
                    or not terms.matches(record.title, record.category)
                    or ACCESSORY.search(record.title)
                ):
                    continue
                seen.add(record.key)
                extra = page.extra()
                result.offers.append(
                    Offer(
                        record.model_copy(update={"category": category}),
                        extra["description"],
                        partial(reader.photo, platform),
                        label,
                        page.note,
                        price=extra["price"],
                        currency=extra["currency"],
                        original=partial(original, reader, platform),
                    )
                )
            except (ValueError, FileRejected, TypeError) as exc:
                if not result.reason:
                    result.reason = str(exc) if isinstance(exc, FileRejected) else "invalid_page"
        return result
