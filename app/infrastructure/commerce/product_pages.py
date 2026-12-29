"""解析公开商品页和本地网页归档。只识别商品区域，不执行页面脚本。"""

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

from app.domain.catalog.catalog import FileRejected, ProductRecord
from app.domain.retrieval.references import category_for
from app.infrastructure.commerce.market_media import image_url


@dataclass(frozen=True)
class Listing:
    platform: str
    code: str
    url: str
    sku: str | None = None


def listing(raw: str) -> Listing:
    """从受支持的地址重建商品链接，绝不透传分享参数、账号、端口或跳转地址。"""
    if not raw or len(raw) > 4096 or re.search(r"[\s\\\x00-\x1f]", raw):
        raise FileRejected("invalid_url")
    try:
        u = urlsplit(raw)
        host = u.hostname
        query = parse_qs(u.query, max_num_fields=80)
    except ValueError:
        raise FileRejected("invalid_url") from None
    if not host or u.scheme != "https" or u.netloc.lower() != host:
        raise FileRejected("invalid_url")
    if host in {"item.taobao.com", "detail.tmall.com", "item.m.taobao.com"} and u.path in {
        "/item.htm",
        "/item.htm/",
        "/item.html",
    }:
        ids = query.get("id", [])
        skus = query.get("skuId", [])
        if len(ids) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{5,80}", ids[0]):
            if skus and (len(skus) != 1 or not re.fullmatch(r"\d{3,22}", skus[0])):
                raise FileRejected("invalid_url")
            site = "detail.tmall.com" if host == "detail.tmall.com" else "item.taobao.com"
            url = f"https://{site}/item.htm?id={ids[0]}"
            if skus:
                url += "&skuId=" + skus[0]
            return Listing("taobao", ids[0], url, skus[0] if skus else None)
    if host in {"item.jd.com", "item.m.jd.com"}:
        m = re.fullmatch(r"/(product/)?([A-Za-z0-9_-]{5,80})\.html", u.path)
        if m:
            code = m[2]
            if re.fullmatch(r"\d{5,22}", code):
                return Listing("jd", code, f"https://item.jd.com/{code}.html")
            if m[1]:
                return Listing("jd", code, f"https://item.jd.com/product/{code}.html")
    if host in {"amazon.com", "www.amazon.com"}:
        m = re.fullmatch(r"/(?:[^/]+/)?(?:dp|gp/product|gp/aw/d)/([a-zA-Z0-9]{10})(?:/.*)?", u.path)
        if m:
            code = m[1].upper()
            return Listing("amazon", code, f"https://www.amazon.com/dp/{code}")
    raise FileRejected("invalid_url")


def photo_url(platform, raw):
    url = image_url(platform, raw)
    if platform == "jd":
        # 商品页图集常提供 s114x114_jfs 缩略版。
        url = re.sub(r"(/n1/)s\d+x\d+_jfs/", r"\1jfs/", url)
    if platform == "amazon":
        url = re.sub(r"\._[A-Za-z0-9_,+-]+_\.(jpe?g|png|webp)$", r".\1", url, flags=re.IGNORECASE)
    return url


@dataclass(frozen=True)
class Selectors:
    title: str
    main: str
    detail: str
    brand: str


# 匹配单个 id 或 class。限定前缀兼容带哈希的淘宝组件名。
SITES = {
    "taobao": Selectors(
        r"j_title|tb-main-title|maintitle(?:--.*)?|main-title(?:--.*)?",
        r"j_imgbooth|j_ulthumb|tb-gallery|tb-booth|tb-thumb|mainpic(?:--.*)?|picgallery(?:--.*)?|mainpicwrap(?:--.*)?",
        r"description|j_divitemdesc|j_descv4|j_description|descv8(?:--.*)?|itemdesc(?:--.*)?|desccontent(?:--.*)?|desc--.*",
        r"tb-brand|j_brand",
    ),
    "jd": Selectors(
        r"sku-name|sku-name-title",
        r"spec-img|spec-list|spec-items|spec-n1|main-img(?:-\d+)?",
        r"j-detail-content|detail-content|ssd-module|ssd-module-wrap|p-description",
        r"parameter-brand|j-brand",
    ),
    "amazon": Selectors(
        r"producttitle",
        r"landingimage|imgblkfront|main-image-container|altimages|imagethumbnail",
        r"aplus|aplus_feature_div|aplus-v2|productdescription|productdescription_feature_div|aplus3p_feature_div",
        r"bylineinfo",
    ),
}
VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
IGNORE = re.compile(
    r"recommend|related|sponsor|(?<!p)review|comment|similar|comparison|crosssell|also-bought|guess-you|cart-add",
    re.IGNORECASE,
)
BLOCK = re.compile(
    r"robot check|captcha|verify you are human|access denied|安全验证|访问验证|请登录|登录淘宝|京东登录|滑块验证|验证中心",
    re.IGNORECASE,
)


def clean(value, limit):
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def structured(raw):
    """只采纳商品对象，忽略 ItemList、推荐位等嵌套对象。"""
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    if isinstance(data, dict):
        data = data.get("@graph", [data])
    if isinstance(data, list):
        products = [x for x in data if isinstance(x, dict) and x.get("@type") == "Product"]
        if len(products) == 1:
            return products[0]
    return {}


class ProductPage(HTMLParser):
    def __init__(self, item):
        super().__init__()
        self.item = item
        self.rules = SITES[item.platform]
        self.stack = []
        self.fields = {"title": [], "page": [], "brand": [], "brand-value": [], "price": []}
        self.meta = {}
        self.ld = {}
        self.main = {}
        self.detail = {}
        self.sku = ""
        self.css = ""
        self.note = ""
        self.blocked = False

    def add(self, role, raw):
        url = photo_url(self.item.platform, raw)
        group = self.main if role == "main" else self.detail
        if url and len(group) < 80:
            group[url] = None
            return True
        return False

    def role(self, tag, attrs):
        parent = self.stack[-1][1] if self.stack else ""
        # 部分京东页面在评论区有未配对的容器，唯一的商品介绍根节点重新开始作用域。
        if self.item.platform == "jd" and attrs.get("id") == "J-detail-content":
            return "detail"
        if parent == "ignore" or tag in {"nav", "footer", "aside", "template", "iframe"}:
            return "ignore"
        tokens = (attrs.get("id", "") + " " + attrs.get("class", ""))[:1024].lower().split()
        if any(IGNORE.search(t) for t in tokens):
            return "ignore"
        if tag == "script":
            return "json" if attrs.get("type", "").lower() == "application/ld+json" else "script"
        if tag == "title":
            return "page"
        if (
            "captchacharacters" in tokens
            or "captchainput" in tokens
            or "validatecaptcha" in attrs.get("action", "").lower()
        ):
            self.blocked = True
        for field in ("detail", "main", "title", "brand"):
            if any(re.fullmatch(getattr(self.rules, field), t) for t in tokens):
                return field
        if parent in ("detail", "main"):
            return parent
        if self.item.platform == "amazon":
            if "po-brand" in tokens:
                return "brand-row"
            if parent == "brand-row" and "po-break-word" in tokens:
                return "brand-value"
            if any(
                t in {"coreprice_feature_div", "corepricedisplay_desktop_feature_div"}
                for t in tokens
            ):
                return "offer"
            if parent == "offer" and "a-price" in tokens:
                return "price-group"
            if parent == "price-group" and "a-offscreen" in tokens and not self.fields["price"]:
                return "price"
        return parent

    def image(self, attrs, role):
        if role not in ("main", "detail"):
            return
        if attrs.get("data-old-hires") and self.add(role, attrs["data-old-hires"]):
            return
        if self.item.platform == "amazon" and attrs.get("data-a-dynamic-image"):
            try:
                sizes = json.loads(attrs["data-a-dynamic-image"])
                if isinstance(sizes, dict):
                    ordered = sorted(
                        (v[0], url)
                        for url, v in sizes.items()
                        if isinstance(v, list) and v and type(v[0]) is int
                    )
                    if any(self.add(role, url) for _, url in reversed(ordered)):
                        return
            except (ValueError, RecursionError):
                pass
        for key in (
            "data-ks-lazyload",
            "data-lazyload",
            "data-lazy-img",
            "data-src",
            "data-original",
            "data-origin",
            "src",
        ):
            if attrs.get(key) and self.add(role, attrs[key]):
                return

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        role = self.role(tag, a)
        if tag not in VOID:
            if len(self.stack) >= 256:
                raise FileRejected("invalid_page")
            self.stack.append((tag, role))
        if role == "ignore":
            return
        if tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop", "")).lower()
            if key in {
                "og:title",
                "og:image",
                "og:description",
                "product:brand",
                "product:price:amount",
                "product:price:currency",
                "description",
                "price",
                "pricecurrency",
                "brand",
                "image",
            }:
                self.meta.setdefault(key, a.get("content", ""))
        if tag == "img":
            if role == "main" and a.get("id") in {"landingImage", "spec-img", "J_ImgBooth"}:
                gallery, self.main = self.main, {}
                self.image(a, role)
                self.main.update(gallery)
            else:
                self.image(a, role)
        if role == "detail":
            self.backgrounds(a.get("style", ""))
            if self.item.platform == "jd" and not self.css:
                match = re.fullmatch(
                    r"(?:https:)?//sku-market-gw\.jd\.com(/css/pc/\d{5,22}\.css)(?:\?[^#]*)?",
                    a.get("cssurl", ""),
                )
                if match:
                    self.css = "https://sku-market-gw.jd.com" + match[1]

    def backgrounds(self, data):
        for url in re.findall(r"""url\(\s*["']?((?:https?:)?//[^'")\s]{1,1600})""", data):
            self.add("detail", url)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if not self.stack:
            return
        tag, role = self.stack[-1]
        if role == "json" and not self.ld:
            self.ld = structured(data)
        elif role == "script" and self.item.platform == "jd" and not self.sku:
            m = re.search(r"""\bskuid['"]?\s*:\s*['"]?(\d{5,22})\b""", data, re.IGNORECASE)
            if m:
                self.sku = m[1]
        elif tag == "style" and role == "detail":
            self.backgrounds(data)
        elif role in self.fields and len(self.fields[role]) < 15:
            self.fields[role].append(data[:300])

    def text(self, field):
        return clean(" ".join(self.fields[field]), 300)

    def record(self, category, main_limit, detail_limit, approved):
        item = self.item
        title = clean(
            self.text("title")
            or self.ld.get("name")
            or self.meta.get("og:title")
            or self.text("page"),
            100,
        )
        if item.platform == "jd":
            title = re.sub(r"\s+收藏$", "", title)
        if not title:
            raise FileRejected("missing_title")
        brand = self.ld.get("brand")
        if isinstance(brand, dict):
            brand = brand.get("name")
        brand = clean(
            brand
            or self.meta.get("product:brand")
            or self.meta.get("brand")
            or self.text("brand-value")
            or self.text("brand"),
            80,
        )
        brand = re.sub(
            r"^(?:品牌[：:]?\s*|Visit the |Brand:\s*)| Store$", "", brand, flags=re.IGNORECASE
        )
        if not brand and item.platform == "jd":
            found = re.match(r"([^（【]{1,16}（[^）]{1,26}）)", title)
            if found:
                brand = found[1]
        images = self.ld.get("image", [])
        for img in images[:20] if isinstance(images, list) else [images]:
            if isinstance(img, dict):
                img = img.get("contentUrl") or img.get("url")
            self.add("main", img)
        if not self.main:
            self.add("main", self.meta.get("og:image") or self.meta.get("image"))
        main = list(self.main)[:main_limit]
        details = [url for url in self.detail if url not in self.main][:detail_limit]
        if not main and not details:
            raise FileRejected("no_product_images")
        code = item.code
        if item.platform == "jd" and not code.isdigit() and self.sku:
            code = self.sku
        return ProductRecord(
            platform=item.platform,
            product_id=code,
            sku_id=item.sku,
            source=item.url,
            title=title,
            category=category
            or category_for(title)
            or clean(self.ld.get("category"), 32)
            or "未确认",
            brand=brand,
            approved=approved,
            main_images=main,
            detail_images=details,
        )

    def extra(self):
        offers = self.ld.get("offers")
        if isinstance(offers, list) and offers:
            offers = offers[0]
        offers = offers if isinstance(offers, dict) else {}
        amount = (
            offers.get("price") or self.meta.get("product:price:amount") or self.meta.get("price")
        )
        currency = (
            offers.get("priceCurrency")
            or self.meta.get("product:price:currency")
            or self.meta.get("pricecurrency")
        )
        return {
            "price": clean(str(amount) if amount else self.text("price"), 32),
            "currency": clean(currency, 8),
            "description": clean(
                self.ld.get("description")
                or self.meta.get("og:description")
                or self.meta.get("description"),
                500,
            ),
        }


def parse_page(item, html):
    parser = ProductPage(item)
    try:
        parser.feed(html)
        parser.close()
    except (AssertionError, ValueError, RecursionError):
        raise FileRejected("invalid_page") from None
    if parser.blocked or BLOCK.search(parser.text("page")):
        raise FileRejected("access_challenge")
    return parser
