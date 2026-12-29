"""各平台静态商品图片白名单。公开页面与平台图搜共享。"""

import re
from html import unescape

CDNS = {
    "taobao": {
        "img.alicdn.com",
        "gw.alicdn.com",
        "gw2.alicdn.com",
        "img01.taobaocdn.com",
        "img02.taobaocdn.com",
        "img03.taobaocdn.com",
        "img04.taobaocdn.com",
    },
    "jd": {
        "m.360buyimg.com",
        "img.360buyimg.com",
        *(f"img{i}.360buyimg.com" for i in range(10, 31)),
    },
    "amazon": {
        "m.media-amazon.com",
        "images-na.ssl-images-amazon.com",
        "images.amazon.com",
        "images-eu.ssl-images-amazon.com",
    },
}


def image_url(platform, raw):
    if isinstance(raw, dict):
        raw = raw.get("url") or raw.get("src")
    if not isinstance(raw, str) or len(raw) > 1600:
        return ""
    raw = unescape(raw.strip())
    # 仅重建已知图片 CDN 的静态资源。移除跟踪参数、京东 DPG 及淘系缩略后缀。
    match = re.fullmatch(r"(?:https?:)?//([a-zA-Z0-9.-]+)(/[^?#]+)(?:\?[^#]*)?", raw)
    if not match or match[1].lower() not in CDNS[platform]:
        return ""
    path = match[2]
    if ".." in path or re.search(r"%2[ef]|%5c|%25", path, re.IGNORECASE):
        return ""
    if platform == "jd":
        path = re.sub(r"\.dpg$", "", path, flags=re.IGNORECASE)
        path = re.sub(r"^/n\d+/", "/n1/", path)
    if platform == "taobao":
        path = re.sub(r"(?i)(\.(?:png|jpe?g|webp))_\d+x\d+.*$", r"\1", path)
    if not re.fullmatch(r"/[A-Za-z0-9./%_+!(),@~-]+\.(?:jpe?g|webp|png)", path, re.IGNORECASE):
        return ""
    return "https://" + match[1].lower() + path
