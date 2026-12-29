"""将 MySQL 商品与原图导出成离线预览和可审核的商品清单。"""

import csv
import re
from html import escape
from pathlib import Path

from app.domain.catalog.catalog import FileRejected, ProductRecord
from app.infrastructure.commerce.product_pages import Listing, listing
from app.infrastructure.commerce.shops import STORES
from app.infrastructure.persistence.mysql_catalog import read_image

TYPES = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}
PLATFORMS = {
    "jd": "京东",
    "amazon": "Amazon",
    "taobao": "淘宝",
    "brand": "品牌官网",
    "pdd": "拼多多",
}


def checked_source(p):
    if p["platform"] == "pdd":
        # 导购页使用拼多多商品签名，不提供数字商品编号或具体 SKU。
        sign = re.fullmatch(
            r"https://www\.miaogou\.net/pdditem/s/(E9[A-Za-z0-9_-]{18,78})\.html",
            p["source_url"],
        )
        if sign and sign[1] == p["product_id"] and not p["sku_id"]:
            return Listing("pdd", sign[1], p["source_url"])
        match = re.fullmatch(
            r"https://mobile\.yangkeduo\.com/poros/h5\?goods_id=(\d{6,20})&sku_id=(\d{6,20})&region=[A-Z]{2}",
            p["source_url"],
            re.ASCII,
        )
        if not match or match.groups() != (p["product_id"], p["sku_id"]):
            raise FileRejected("invalid_pdd_url")
        return Listing("pdd", p["product_id"], p["source_url"], p["sku_id"])
    if p["platform"] != "brand":
        return listing(p["source_url"])
    host = STORES.get(p["brand"])
    if not host or not re.fullmatch(
        rf"https://{re.escape(host)}/products/[a-zA-Z0-9_-]{{1,145}}", p["source_url"]
    ):
        raise FileRejected("invalid_store_url")
    return Listing("brand", p["product_id"], p["source_url"])


def csv_cell(value):
    value = str(value)
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def entries(db):
    with db.cursor() as cur:
        cur.execute("SELECT * FROM products ORDER BY category,platform,id")
        for product in cur.fetchall():
            cur.execute(
                """SELECT pi.image_role, i.sha256, i.mime_type, i.width, i.height
                   FROM product_images pi JOIN images i ON pi.image_sha256=i.sha256
                   WHERE pi.product_pk=%s ORDER BY pi.image_role, pi.sort_order, i.sha256""",
                (product["id"],),
            )
            yield product, cur.fetchall()


def export(db, destination: Path, *, product_ids=None):
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    (destination / "images").mkdir()
    groups = {}
    files = set()
    with (
        (destination / "products.jsonl").open("x", encoding="utf-8") as manifest,
        (destination / "商品清单.csv").open("x", encoding="utf-8-sig", newline="") as out,
    ):
        sheet = csv.writer(out)
        sheet.writerow(
            [
                "品类",
                "来源",
                "商品编号",
                "SKU",
                "名称",
                "品牌",
                "页面价格",
                "币种",
                "主图数",
                "详情图数",
                "主图文件",
                "详情图文件",
                "商品页",
                "采集时间",
            ]
        )
        for p, images in entries(db):
            if product_ids is not None and p["id"] not in product_ids:
                continue
            paths = {"main": [], "detail": []}
            photos = []
            for image in images:
                digest = image["sha256"]
                name = f"images/{digest.hex()}.{TYPES[image['mime_type']]}"
                if name not in files:
                    (destination / name).write_bytes(read_image(db, digest))
                    files.add(name)
                role = image["image_role"]
                paths[role].append(name)
                label = "主图" if role == "main" else "详情图"
                size = f"{image['width']} × {image['height']}"
                photos.append(
                    f'<a href="{name}" target="_blank" rel="noopener" title="{label} · {size}">'
                    f'<img src="{name}" loading="lazy" alt="{label}"><span>{label}</span></a>'
                )
            source = checked_source(p)
            record = ProductRecord(
                platform=p["platform"],
                product_id=p["product_id"],
                sku_id=p["sku_id"] or None,
                title=p["title"],
                category=p["category"],
                brand=p["brand"],
                source=source.url,
                approved=False,
                main_images=paths["main"],
                detail_images=paths["detail"],
            )
            manifest.write(record.model_dump_json() + "\n")
            platform = PLATFORMS[source.platform]
            sheet.writerow(
                map(
                    csv_cell,
                    [
                        record.category,
                        platform,
                        record.product_id,
                        record.sku_id or "",
                        record.title,
                        record.brand,
                        p["price_text"],
                        p["currency"],
                        len(paths["main"]),
                        len(paths["detail"]),
                        " | ".join(paths["main"]),
                        " | ".join(paths["detail"]),
                        source.url,
                        p.get("collected_at", ""),
                    ],
                )
            )
            info = " · ".join(filter(None, [p["brand"], p["price_text"], p["currency"]]))
            if p["platform"] == "pdd":
                info += " · " + p["description"]
            groups.setdefault(record.category, []).append(
                f'<article><div class="photos">{"".join(photos)}</div>'
                f'<h3>{escape(record.title)}</h3><div class="info">{escape(info)}</div>'
                f"<footer>{platform} · {escape(record.listing_id)}"
                f'<a href="{escape(source.url)}" target="_blank" rel="noreferrer">商品页 ↗</a>'
                f"</footer></article>"
            )

    sections = []
    nav = []
    for n, (category, cards) in enumerate(groups.items()):
        nav.append(f'<a href="#c{n}">{escape(category)} · {len(cards)}</a>')
        sections.append(
            f'<section id="c{n}"><a class="top" href="#top">回到分类 ↑</a>'
            f'<h2>{escape(category)}</h2><div class="grid">' + "".join(cards) + "</div></section>"
        )
    count = sum(map(len, groups.values()))
    header = Path(__file__).with_name("catalog_preview.html").read_text("utf-8")
    (destination / "index.html").write_text(
        header
        + f"<p>{count} 款商品 · {len(files)} 张原图 · 点击图片查看原文件</p>"
        + "<nav>"
        + "".join(nav)
        + "</nav></header>"
        + "".join(sections)
        + "</body></html>",
        "utf-8",
    )
