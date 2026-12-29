"""读取商家已有的 Safari 网页归档或 MHTML。只消费归档中的数据，不回源补图。"""

import plistlib
from email import policy
from email.parser import BytesParser
from pathlib import Path

from app.domain.catalog.catalog import FileRejected
from app.domain.design.models import MAX_BYTES
from app.infrastructure.commerce.product_pages import listing, parse_page, photo_url
from app.infrastructure.commerce.public_catalog import decode_photo, html_text

MAX_ARCHIVE = 64 * 1024 * 1024


def resources(path: Path):
    if not path.is_file() or path.stat().st_size > MAX_ARCHIVE:
        raise FileRejected("archive_missing_or_too_large")
    with path.open("rb") as stream:
        raw = stream.read(MAX_ARCHIVE + 1)
    if len(raw) > MAX_ARCHIVE:
        raise FileRejected("archive_missing_or_too_large")
    if path.suffix.lower() == ".webarchive":
        doc = plistlib.loads(raw)

        def part(resource):
            return (
                resource.get("WebResourceURL", ""),
                resource.get("WebResourceMIMEType", ""),
                resource.get("WebResourceData", b""),
                resource.get("WebResourceTextEncodingName", ""),
            )

        yield part(doc["WebMainResource"])
        for resource in doc.get("WebSubresources", []):
            yield part(resource)
    elif path.suffix.lower() in (".mhtml", ".mht"):
        doc = BytesParser(policy=policy.default).parsebytes(raw)
        if not doc.is_multipart():
            raise FileRejected("invalid_archive")
        for data in doc.walk():
            mime = data.get_content_type()
            if mime in {"text/html", "text/css"} or mime.startswith("image/"):
                yield (
                    str(data.get("Content-Location", "")),
                    mime,
                    data.get_payload(decode=True) or b"",
                    data.get_content_charset() or "",
                )
    else:
        raise FileRejected("unsupported_archive")


class ArchiveCatalog:
    def __init__(self):
        self.images = {}

    def page(self, path):
        self.images.clear()
        try:
            parts = resources(path)
            url, mime, raw, encoding = next(parts)
            if mime != "text/html" or not isinstance(raw, bytes):
                raise FileRejected("invalid_archive")
            item = listing(url)
            page = parse_page(item, html_text(raw, encoding))
            for i, (url, mime, data, _) in enumerate(parts):
                if i >= 3000:
                    raise FileRejected("archive_resource_limit")
                if not isinstance(data, bytes) or not isinstance(url, str):
                    continue
                if (
                    page.css
                    and mime == "text/css"
                    and url.split("?")[0] == page.css
                    and len(data) <= 1_000_000
                ):
                    page.backgrounds(data.decode("utf-8", "replace"))
                if mime.startswith("image/") and len(data) <= MAX_BYTES:
                    key = photo_url(item.platform, url)
                    if key and len(data) > len(self.images.get(key, b"")):
                        self.images[key] = data
            return page
        except FileRejected:
            raise
        except Exception as exc:
            raise FileRejected("invalid_archive") from exc

    def photo(self, platform, url):
        return decode_photo(self.photo_bytes(platform, url))

    def photo_bytes(self, platform, url):
        if url not in self.images:
            raise FileRejected("missing_archive_image")
        return self.images[url]
