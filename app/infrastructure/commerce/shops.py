"""按品类查询品牌公开商品集合。主机、路径与图片来源均受限。"""

import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest

import httpx
from PIL import Image

from app.domain.design.models import StudioError
from app.domain.retrieval.references import Product
from app.infrastructure.vision.local import decode

STORES = {
    "JLab": "www.jlab.com",
    "Skullcandy": "www.skullcandy.com",
    "Stanley": "www.stanley1913.com",
    "Keychron": "www.keychron.com",
    "Glossier": "www.glossier.com",
    "TOM BIHN": "www.tombihn.com",
    "POPFLEX": "www.popflexactive.com",
    "Allbirds": "www.allbirds.com",
    "Native Union": "www.nativeunion.com",
    "Nordgreen": "www.nordgreen.com",
}
COLLECTIONS = {
    "头戴式耳机": [("JLab", "wireless-headphones"), ("Skullcandy", "noise-canceling-headphones")],
    "游戏耳机": [("JLab", "gaming-headsets")],
    "入耳式耳机": [("JLab", "true-wireless-earbuds"), ("Skullcandy", "earbuds")],
    "音箱": [("JLab", "portable-bluetooth-speakers"), ("Skullcandy", "speakers")],
    "随行杯": [("Stanley", "tumblers")],
    "水瓶": [("Stanley", "water-bottles")],
    "鼠标": [("Keychron", "bluetooth-wireless-mouse")],
    "键盘": [("Keychron", "all-keyboards")],
    "香水": [("Glossier", "fragrance")],
    "唇妆": [("Glossier", "lip")],
    "护肤品": [("Glossier", "skincare")],
    "彩妆": [("Glossier", "makeup")],
    "运动鞋": [("Allbirds", "all-shoes-mens-and-womens")],
    "运动裤": [("POPFLEX", "leggings")],
    "背包": [("TOM BIHN", "backpacks"), ("POPFLEX", "backpacks")],
    "手提包": [("TOM BIHN", "tote-bags")],
    "手表": [("Nordgreen", "watches-with-leather-straps")],
    "充电器": [("Native Union", "gan-chargers")],
    "充电宝": [("Native Union", "power-bank")],
    "手机壳": [("Native Union", "iphone-cases")],
    "小零食": [],  # 已收录本地图库，暂无品牌公开目录。
}


def text_only(raw, n):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(raw or "")[:5000])).split())[:n]


def shop_image(raw):
    # 重建固定 CDN URL，只接受公开商品图片路径和版本号。
    if not isinstance(raw, str) or len(raw) > 1500:
        return ""
    match = re.fullmatch(
        r"https://cdn\.shopify\.com(/s/files/[A-Za-z0-9/_.%~-]+\.(?:png|jpg|jpeg|webp))(?:\?v=(\d+))?",
        raw,
        re.IGNORECASE,
    )
    if not match or ".." in raw or re.search(r"%2[ef]|%5c", raw, re.IGNORECASE):
        return ""
    version = "v=" + match[2] + "&" if match[2] else ""
    return "https://cdn.shopify.com" + match[1] + "?" + version + "width=600"


def products(store, raw):
    data = json.loads(raw)
    result = []
    for item in data.get("products", [])[:12]:
        title = text_only(item.get("title"), 86)
        handle = item.get("handle", "")
        if not title or not re.fullmatch(r"[a-zA-Z0-9_-]{1,220}", handle):
            continue
        if re.search(
            r"\b(replacement|gift card|refill|ear pads|accessor(y|ies)|spare|straps? only)\b",
            title,
            re.IGNORECASE,
        ):
            continue
        images = tuple(
            dict.fromkeys(
                src for img in item.get("images", [])[:6] if (src := shop_image(img.get("src")))
            )
        )
        if not images:
            continue
        result.append(
            Product(
                store,
                title,
                "https://" + STORES[store] + "/products/" + handle,
                text_only(item.get("body_html"), 1250),
                images,
            )
        )
    return result


class PublicPhotos:
    hosts: frozenset[str]

    def __init__(self, transport=None):
        self.transport = transport

    def _get(self, url, limit):
        address = httpx.URL(url)
        if (
            address.scheme != "https"
            or address.host not in self.hosts
            or address.port
            or address.userinfo
        ):
            raise ValueError
        start = time.monotonic()
        with (
            httpx.Client(
                transport=self.transport, timeout=5, follow_redirects=False, trust_env=False
            ) as client,
            client.stream("GET", address) as response,
        ):
            response.raise_for_status()
            buf = bytearray()
            for b in response.iter_bytes(chunk_size=65536):
                if len(buf) + len(b) > limit or time.monotonic() - start > 9:
                    raise ValueError
                buf.extend(b)
            return bytes(buf)

    @staticmethod
    def _batch(items, fetch):
        results = {}
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="shop-io") as pool:
            jobs = {pool.submit(fetch, item): item for item in items}
            for job in as_completed(jobs):
                try:
                    results[jobs[job]] = job.result()
                except (
                    httpx.HTTPError,
                    httpx.InvalidURL,
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    StudioError,
                    RecursionError,
                ):
                    continue
        return results

    def _photo(self, url):
        pic = decode(self._get(url, 4_000_000), min_side=220)
        pic.thumbnail((640, 640), Image.Resampling.LANCZOS)
        rgb = Image.new("RGB", pic.size, "white")
        rgb.paste(pic, mask=pic.getchannel("A"))
        return rgb

    def photos(self, urls):
        return self._batch(urls, self._photo)


class Storefronts(PublicPhotos):
    hosts = frozenset((*STORES.values(), "cdn.shopify.com"))

    def _catalog(self, item):
        shop, slug = item
        raw = self._get(
            f"https://{STORES[shop]}/collections/{slug}/products.json?limit=12", 2_000_000
        )
        return products(shop, raw)

    def find(self, category):
        feeds = COLLECTIONS[category]
        if not feeds:
            return []
        rows = self._batch(feeds, self._catalog)
        if not rows:
            raise StudioError("店铺目录暂时不可用。")
        # 多家店交替取样，避免单店的同色变体挤占全部参考位。
        return [p for group in zip_longest(*(rows.get(k, []) for k in feeds)) for p in group if p]
