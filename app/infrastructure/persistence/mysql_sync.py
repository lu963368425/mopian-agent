"""按 MySQL 中的商品、角色和原文件摘要增量同步。进度随目标向量库保存。"""

from collections import Counter
from hashlib import sha256

from app.domain.catalog.catalog import FileRejected, ProductRecord
from app.infrastructure.commerce.public_catalog import decode_photo
from app.infrastructure.embedding.visual_encoder import DESIGN, SUBJECT

VERSION = f"mysql-v1/{SUBJECT}/{DESIGN}"
SCHEMA = """
CREATE TABLE IF NOT EXISTS mysql_image_sync (
    version TEXT NOT NULL, product_key TEXT NOT NULL, role TEXT NOT NULL,
    digest TEXT NOT NULL, segment INTEGER NOT NULL, state TEXT NOT NULL,
    asset_id TEXT, reason TEXT NOT NULL,
    PRIMARY KEY(version, product_key, role, digest, segment)
)
"""


def associations(db):
    # 不按商品自增 ID 截断。旧商品追加的详情图同样需要进入设计库。
    with db.cursor() as cur:
        cur.execute("""
            SELECT p.platform,p.product_id,p.sku_id,p.title,p.brand,p.category,
                   p.source_url, pi.image_role, pi.image_sha256, pi.source_url AS image_url
              FROM products p JOIN product_images pi ON p.id=pi.product_pk
             ORDER BY p.id,pi.image_role,pi.sort_order,pi.image_sha256
        """)
        return cur.fetchall()


def load_photo(db, digest):
    with db.cursor() as cur:
        cur.execute("SELECT content FROM images WHERE sha256=%s", (digest,))
        image = cur.fetchone()
    if not image or sha256(image["content"]).digest() != digest:
        raise FileRejected("corrupt_or_missing_blob")
    return decode_photo(image["content"])


def completed(index):
    with index.connect(write=True) as conn:
        conn.execute(SCHEMA)
        # 把同一原图的全部切片作为一次提交，手动移除任一向量后下一次可以重建。
        rows = conn.execute(
            """
            SELECT s.product_key,s.role,s.digest FROM mysql_image_sync s
            LEFT JOIN embeddings e ON e.id=s.asset_id AND
                ((s.role='main' AND e.space='subject' AND e.encoder=?) OR
                 (s.role='detail' AND e.space='design' AND e.encoder=?))
            WHERE s.version=? GROUP BY s.product_key,s.role,s.digest
            HAVING SUM(CASE WHEN s.state='filtered' OR e.id IS NOT NULL THEN 0 ELSE 1 END)=0
        """,
            (SUBJECT, DESIGN, VERSION),
        )
        return set(rows)


def commit_image(index, key, events):
    with index.connect(write=True) as conn:
        conn.execute(SCHEMA)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """DELETE FROM mysql_image_sync WHERE version=? AND product_key=?
                     AND role=? AND digest=?""",
            (VERSION, *key),
        )
        conn.executemany(
            "INSERT INTO mysql_image_sync VALUES(?,?,?,?,?,?,?,?)",
            [
                (
                    VERSION,
                    *key,
                    e.get("segment", 1),
                    e["status"],
                    e.get("asset_id"),
                    e.get("reason", ""),
                )
                for e in events
            ],
        )


def sync(db, importer, index, *, limit=None, emit=None, progress=None):
    rows = associations(db)
    finished = completed(index)
    counts = Counter()
    reasons = Counter()
    processed = 0
    skipped = 0
    for n, r in enumerate(rows, 1):
        role = r["image_role"]
        digest = r["image_sha256"]
        url = r["image_url"]
        product = ProductRecord(
            platform=r["platform"],
            product_id=r["product_id"],
            sku_id=r["sku_id"] or None,
            title=r["title"],
            brand=r["brand"],
            category=r["category"],
            source=r["source_url"],
            approved=True,
            main_images=[url] if role == "main" else [],
            detail_images=[url] if role == "detail" else [],
        )
        key = (product.key, role, digest.hex())
        if key in finished:
            skipped += 1
            continue
        if limit is not None and processed >= limit:
            continue
        events = []
        # 直接读取 MySQL BLOB。图片 URL 仅用于来源追溯，永远不参与下载。
        importer.run([(n, product, "")], lambda _, d=digest: load_photo(db, d), events.append)
        for event in events:
            # 既有导入器对复用同一主图的详情图返回主体 ID，不将它当成设计向量。
            if role == "detail" and event.get("asset_id", "").startswith("market:subject:"):
                event.update(status="filtered", reason="same_as_main")
            counts[event["status"]] += 1
            if "reason" in event:
                reasons[event["reason"]] += 1
            if emit:
                emit(dict(event, product=product.key, digest=key[2], image_role=role))
        if events and all(
            e["status"] in {"subject", "design", "duplicate", "filtered"} for e in events
        ):
            commit_image(index, key, events)
        processed += 1
        if progress and processed % 50 == 0:
            progress(processed, counts)
    return {
        "links": len(rows),
        "skipped": skipped,
        "processed": processed,
        "remaining": len(rows) - skipped - processed,
        "results": dict(counts),
        "reasons": dict(reasons),
        "totals": index.counts(),
    }
