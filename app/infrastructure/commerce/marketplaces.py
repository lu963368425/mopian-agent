"""受限的图片搜索入口。只向启用的固定服务发送商品主体，图片下载不带搜索凭据。"""

import base64
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import httpx
from PIL import Image

from app.domain.retrieval.references import PlatformReport, Product
from app.infrastructure.commerce.market_media import CDNS, image_url
from app.infrastructure.commerce.shops import PublicPhotos, text_only
from app.infrastructure.config import MarketSettings
from app.infrastructure.queue.task_state import guard_external

NAMES = {"taobao": "淘宝", "jd": "京东", "amazon": "Amazon"}
ONEBOUND = "https://api-gw.onebound.cn/"
SCRAPELY = "https://api.scrapelyserp.com/v1/"


class LookupFailure(Exception):
    """只传递可向用户展示的固定错误信息。"""


LOOKUP_ERRORS = (
    LookupFailure,
    httpx.HTTPError,
    httpx.InvalidURL,
    OSError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    RecursionError,
)


def preview(subject: Image.Image) -> str:
    # 重新绘制，舍弃 EXIF、原文件名和透明区域中的内容。
    thumb = subject.convert("RGBA")
    thumb.thumbnail((704, 704), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (768, 768), "white")
    canvas.paste(
        thumb, ((768 - thumb.width) // 2, (768 - thumb.height) // 2), thumb.getchannel("A")
    )
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def image_list(platform, rows):
    if isinstance(rows, dict):
        rows = rows.get("item_img", rows.get("images", [rows]))
    if not isinstance(rows, list):
        rows = [rows]
    return tuple(dict.fromkeys(src for raw in rows[:32] if (src := image_url(platform, raw))))


def listing_id(platform, row):
    # 不直接使用供应商返回的跳转链接。
    raw = str(row.get("num_iid") or row.get("sku_id") or row.get("item_id") or "")
    link = urlsplit(str(row.get("detail_url") or "")[:1500])
    if platform == "jd":
        found = re.fullmatch(r"/(?:product/)?(\d{5,22})\.html", link.path)
        code = found[1] if found else raw
        if re.fullmatch(r"\d{5,22}", code):
            return code, f"https://item.jd.com/{code}.html"
    else:
        code = parse_qs(link.query).get("id", [""])[0] or raw
        if re.fullmatch(r"[A-Za-z0-9_-]{5,180}", code):
            host = "detail.tmall.com" if link.hostname == "detail.tmall.com" else "item.taobao.com"
            return code, f"https://{host}/item.htm?id={code}"
    return "", ""


def unpack(body):
    data = body.get("items", body.get("data", body))
    return data.get("item", data) if isinstance(data, dict) else data


def parse_details(platform, data, product):
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        raise LookupFailure("详情格式异常")
    desc = data.get("desc") or data.get("description") or ""
    html = desc[:600_000] if isinstance(desc, str) else ""
    sources = re.findall(
        r"""(?:data-lazyload|data-lazy-img|data-src|data-original|src)\s*=\s*["']([^"']{1,1600})["']""",
        html,
        re.IGNORECASE,
    )
    images = image_list(platform, sources) + image_list(platform, data.get("desc_imgs", []))
    gallery = image_list(platform, data.get("item_imgs") or data.get("images") or [])
    # Amazon 图集首项是主图，常与搜索缩略图只有尺寸后缀不同。
    if platform == "amazon" and gallery:
        product = replace(product, images=gallery[:1])
        gallery = gallery[1:]
    details = tuple(dict.fromkeys(i for i in images if i not in product.images))
    return replace(
        product,
        details=details,
        gallery=tuple(i for i in gallery if i not in product.images and i not in details),
        description=text_only(desc, 1250) or product.description,
    )


def request_json(transport, method, url, **kwargs):
    # 万邦要求 key 放在查询参数中。直接调用 transport，避免 httpx 客户端在 INFO 级别记录完整 URL。
    start = time.monotonic()
    req = httpx.Request(
        method, url, extensions={"timeout": httpx.Timeout(12, connect=5).as_dict()}, **kwargs
    )
    sender = transport or httpx.HTTPTransport(trust_env=False, retries=0)
    try:
        resp = sender.handle_request(req)
        try:
            if not resp.is_success:
                if resp.status_code in (401, 403):
                    raise LookupFailure("图搜服务暂不可用")
                if resp.status_code in (402, 429):
                    raise LookupFailure("服务繁忙，请稍后重试")
                raise LookupFailure(f"服务返回 HTTP {resp.status_code}")
            raw = bytearray()
            for chunk in resp.iter_bytes(chunk_size=65536):
                if len(raw) + len(chunk) > 3_000_000 or time.monotonic() - start > 18:
                    raise LookupFailure("服务响应超限")
                raw.extend(chunk)
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise LookupFailure("服务返回格式异常")
            return data
        finally:
            resp.close()
    finally:
        if transport is None:
            sender.close()


class Marketplaces(PublicPhotos):
    hosts = frozenset().union(*CDNS.values())

    def __init__(self, config: MarketSettings, transport=None):
        super().__init__(transport)
        self.cfg = config

    def _one(self, platform, action, form=None, **params):
        kind = "tglobal" if platform == "taobao" else "jd"
        body = request_json(
            self.transport,
            "POST" if form else "GET",
            f"{ONEBOUND}{kind}/{action}/",
            params={"key": self.cfg.onebound_key, "secret": self.cfg.onebound_secret, **params},
            data=form,
        )
        code = str(body.get("error_code", "0000"))
        if code == "2000":
            return []
        if code not in {"0000", "0"}:
            if not re.fullmatch(r"\d{4}", code):
                raise LookupFailure("服务返回异常")
            raise LookupFailure(f"检索暂不可用（{code}）")
        return unpack(body)

    def _china(self, platform, jpeg):
        upload = self._one(platform, "upload_img", {"imgcode": jpeg})
        if isinstance(upload, list) and upload:
            upload = upload[0]
        if not isinstance(upload, dict):
            raise LookupFailure("未获得上传标识")
        token = str(
            (upload.get("name") if platform == "taobao" else "")
            or upload.get("url")
            or upload.get("imgid")
            or upload.get("img_url")
            or upload.get("pic_url")
            or upload.get("name")
            or ""
        )
        if token.startswith(("http:", "https:", "//")):
            token = image_url(platform, token)
        elif not re.fullmatch(r"[a-zA-Z0-9._/-]{1,512}", token) or ".." in token:
            token = ""
        if not token or str(upload.get("status", "1")) in ("0", "false"):
            raise LookupFailure("图片上传失败")
        rows = self._one(platform, "item_search_img", imgid=token)
        if not isinstance(rows, list):
            raise LookupFailure("图搜返回格式异常")
        hits = {}
        for row in rows[:40]:
            if not isinstance(row, dict):
                continue
            try:
                code, url = listing_id(platform, row)
            except ValueError:
                continue
            img = image_url(platform, row.get("pic_url"))
            if code and img and code not in hits:
                hits[code] = Product(
                    NAMES[platform],
                    text_only(row.get("title"), 100) or NAMES[platform],
                    url,
                    "",
                    (img,),
                    platform=platform,
                    listing_id=code,
                )
        return hits

    def _amazon(self, action, **payload):
        return request_json(
            self.transport,
            "POST",
            SCRAPELY + action,
            headers={"Authorization": "Bearer " + self.cfg.scrapely_key},
            json=payload,
        )

    def _us(self, jpeg):
        body = self._amazon("structured/amazon/image-search", image_base64=jpeg)
        data = body["data"]["results"][0]
        if data.get("status") == "no_match":
            return {}
        if data.get("status") != "ok":
            raise LookupFailure("图片搜索暂不可用")
        matches = data.get("matches", [])
        visual = {r["asin"] for r in matches if r.get("kind") == "visual"}
        hits = {}
        for row in data["products"][:40]:
            code = str(row.get("asin") or row.get("id") or "")
            if not re.fullmatch(r"[A-Z0-9]{10}", code) or (matches and code not in visual):
                continue
            img = image_url("amazon", row.get("image"))
            if img and code not in hits:
                hits[code] = Product(
                    "Amazon",
                    text_only(row.get("title"), 100) or code,
                    f"https://www.amazon.com/dp/{code}",
                    "",
                    (img,),
                    platform="amazon",
                    listing_id=code,
                )
        return hits

    def _detail(self, platform, code, product):
        if platform == "amazon":
            body = self._amazon("products", platform="amazon", ids=[code], tier="full")
            data = body["results"][0]
            if (data.get("id") or data.get("asin")) not in (None, code):
                raise LookupFailure("商品标识不一致")
            data = {**(data.get("full") or {}), **data}
        elif platform == "jd":
            data = self._one(platform, "item_get_desc", num_iid=code, main_sku_id=code)
        else:
            data = self._one(platform, "item_get", num_iid=code)
        return parse_details(platform, data, product)

    def _query(self, platform, jpeg):
        report = PlatformReport(platform=NAMES[platform], status="unavailable")
        try:
            hits = self._us(jpeg) if platform == "amazon" else self._china(platform, jpeg)
            if not hits:
                report.status = "empty"
                report.message = "没有可用的相似商品"
                return [], report
            report.candidates = len(hits)
            # 每个平台只对第一款匹配商品补充一次详情。详情接口不可用仍保留主图。
            key = next(iter(hits))
            try:
                hits[key] = self._detail(platform, key, hits[key])
            except LOOKUP_ERRORS as exc:
                report.message = "详情未取到，" + (
                    str(exc) if isinstance(exc, LookupFailure) else "仅用主图"
                )
            report.status = "ready" if hits[key].details or hits[key].gallery else "partial"
            if report.status == "partial" and not report.message:
                report.message = "仅返回主图"
            products = list(hits.values())[:3]
            for secret in (self.cfg.onebound_key, self.cfg.onebound_secret, self.cfg.scrapely_key):
                if len(secret) >= 8 and secret in str(products):
                    raise LookupFailure("返回内容异常")
            return products, report
        except LookupFailure as exc:
            report.message = str(exc)
        except httpx.TimeoutException:
            report.message = "连接超时"
        except LOOKUP_ERRORS:
            report.message = "连接失败或返回格式异常"
        report.status = "unavailable"
        return [], report

    def search(self, subject):
        jpeg = preview(subject)
        enabled = self.cfg.enabled_platforms()
        if enabled:
            guard_external()
        products, reports = [], []
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="market-io") as pool:
            tasks = [pool.submit(self._query, key, jpeg) for key in enabled]
            for task in tasks:
                items, report = task.result()
                products.extend(items)
                reports.append(report)
        return products, reports
