"""无登录态的公开网页读取。固定商品地址、静态资源域、字节限额与站点访问规则。"""

import re
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from app.domain.catalog.catalog import FileRejected
from app.domain.design.models import MAX_BYTES, StudioError
from app.infrastructure.commerce.product_pages import listing, parse_page, photo_url
from app.infrastructure.vision.local import decode

AGENT = "MopianCatalog"
PAGE_LIMIT = 6 * 1024 * 1024


def html_text(raw, encoding=""):
    if len(raw) > PAGE_LIMIT:
        raise FileRejected("page_too_large")
    # 兼容 GB2312/GBK 老商品页。
    gb = re.search(rb"charset\s*=\s*['\"]?gb(?:k|2312|18030)", raw[:4096], re.IGNORECASE)
    name = "gb18030" if gb or encoding.lower().startswith("gb") else "utf-8-sig"
    return raw.decode(name, errors="replace")


def decode_photo(data):
    if len(data) > MAX_BYTES:
        raise FileRejected("file_too_large")
    try:
        return decode(data, min_side=160)
    except (StudioError, EOFError, TypeError, OverflowError):
        raise FileRejected("invalid_image") from None


class PublicCatalog:
    def __init__(self, transport=None, pause=time.sleep, *, budget=None):
        self.deadline = time.monotonic() + budget if budget is not None else None
        self.client = httpx.Client(
            transport=transport,
            trust_env=False,
            timeout=httpx.Timeout(9, connect=5),
            follow_redirects=False,
        )
        self.pause = pause
        self.rules = {}
        self.last = {}
        self.stopped = {}

    def close(self):
        self.client.close()

    def _read(self, url, limit, robots=False):
        if self.deadline and time.monotonic() >= self.deadline:
            raise FileRejected("timeout")
        host = urlsplit(url).hostname
        if host in self.stopped:
            raise FileRejected(self.stopped[host])
        if not robots and host not in self.rules:
            try:
                raw, _ = self._read(f"https://{host}/robots.txt", 512 * 1024, robots=True)
            except FileRejected as exc:
                if str(exc) not in ("http_404", "http_405", "http_410"):
                    self.stopped[host] = "robots_unavailable"
                    raise FileRejected("robots_unavailable") from None
                raw = b""
            rules = RobotFileParser()
            try:
                rules.parse(raw.decode("utf-8-sig", "replace").splitlines())
            except (ValueError, OverflowError):
                self.stopped[host] = "robots_unavailable"
                raise FileRejected("robots_unavailable") from None
            self.rules[host] = rules
        delay = 1
        if not robots:
            rules = self.rules[host]
            if not rules.can_fetch(AGENT, url):
                raise FileRejected("robots_denied")
            delay = max(1, rules.crawl_delay(AGENT) or 1)
            if delay > 60:
                raise FileRejected("crawl_delay_too_long")
        if host in self.last:
            wait = max(0, delay - (time.monotonic() - self.last[host]))
            if self.deadline and time.monotonic() + wait >= self.deadline:
                raise FileRejected("timeout")
            self.pause(wait)
        start = self.last[host] = time.monotonic()
        # 每次都构造无 Cookie 请求，避免继承上一个商品页面的会话。
        req = httpx.Request(
            "GET", url, headers={"User-Agent": AGENT + "/1.0", "Accept-Encoding": "identity"}
        )
        try:
            response = self.client.send(req, stream=True)
            try:
                code = response.status_code
                if code in (401, 403, 429, 503):
                    self.stopped[host] = f"http_{code}"
                if code != 200:
                    raise FileRejected("redirect" if response.is_redirect else f"http_{code}")
                if response.headers.get("content-encoding", "identity").lower() not in (
                    "",
                    "identity",
                ):
                    raise FileRejected("unexpected_encoding")
                if robots and "text/html" in response.headers.get("content-type", "").lower():
                    raise FileRejected("robots_unavailable")
                content = bytearray()
                for chunk in response.iter_bytes(65536):
                    if len(content) + len(chunk) > limit:
                        raise FileRejected(
                            "file_too_large" if limit == MAX_BYTES else "page_too_large"
                        )
                    if time.monotonic() - start > 25 or (
                        self.deadline and time.monotonic() > self.deadline
                    ):
                        raise FileRejected("timeout")
                    content.extend(chunk)
                return bytes(content), response.charset_encoding or ""
            finally:
                response.close()
        except httpx.TimeoutException:
            raise FileRejected("timeout") from None
        except (httpx.HTTPError, OSError):
            raise FileRejected("network_error") from None

    def page(self, address):
        item = listing(address)
        raw, enc = self._read(item.url, PAGE_LIMIT)
        try:
            page = parse_page(item, html_text(raw, enc))
        except FileRejected as exc:
            if str(exc) == "access_challenge":
                self.stopped[urlsplit(item.url).hostname] = str(exc)
            raise
        # 京东的商品介绍有时只有一张页面明确声明的布局样式表。
        if page.css and not page.detail:
            try:
                css, _ = self._read(page.css, 1_000_000)
                page.backgrounds(css.decode("utf-8", "replace"))
            except FileRejected as exc:
                page.note = "detail_css_" + str(exc)
        return page

    def photo_bytes(self, platform, url):
        if not url or photo_url(platform, url) != url:
            raise FileRejected("unsafe_image")
        raw, _ = self._read(url, MAX_BYTES)
        return raw

    def catalog_original(self, platform, url, data):
        """仅作内部商品参考。京东 n1 常缩到 350 像素，只查一次同域同文件的 n0。"""
        if (
            platform != "jd"
            or not url
            or photo_url("jd", url) != url
            or not urlsplit(url).path.startswith("/n1/jfs/")
        ):
            return url, data
        import numpy as np
        from PIL import Image

        candidate = url.replace("/n1/jfs/", "/n0/jfs/", 1)
        with decode_photo(data) as preview:
            if max(preview.size) >= 720:
                return url, data
            try:
                raw, _ = self._read(candidate, MAX_BYTES)
                with decode_photo(raw) as original:
                    sx, sy = original.width / preview.width, original.height / preview.height
                    if min(sx, sy) < 1.25 or abs(sx / sy - 1) > 0.01:
                        return url, data

                    def raster(im):
                        return np.asarray(
                            im.resize((96, 96), Image.Resampling.LANCZOS), dtype=np.int16
                        )

                    error = np.abs(raster(original) - raster(preview))
                    if error.mean() < 3 and np.percentile(error, 99.5) < 24:
                        return candidate, raw
            except FileRejected:
                pass
        return url, data

    def photo(self, platform, url):
        return decode_photo(self.photo_bytes(platform, url))
