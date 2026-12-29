"""平台和本地清单共用商品、图片来源与向量，沿用已有的 SQLite 任务表。"""

import time
from uuid import uuid4

import numpy as np

from app.domain.catalog.ingestion import Candidate, Work
from app.domain.retrieval.visual import Asset, Vectors
from app.infrastructure.vector.vector_index import SQLiteVectorIndex

SCHEMA = """
CREATE TABLE IF NOT EXISTS market_media(
  id TEXT PRIMARY KEY, space TEXT NOT NULL, product_id TEXT NOT NULL,
  category TEXT NOT NULL, title TEXT NOT NULL, digest TEXT NOT NULL,
  signature BLOB NOT NULL, ratio REAL NOT NULL, png BLOB,
  state TEXT NOT NULL CHECK(state IN ('pending','running','ready','failed','rejected')),
  attempts INTEGER NOT NULL DEFAULT 0, lease_until REAL NOT NULL DEFAULT 0,
  token TEXT, reason TEXT, updated REAL NOT NULL, UNIQUE(space,digest)
);
CREATE INDEX IF NOT EXISTS market_shapes ON market_media(space,ratio);
CREATE TABLE IF NOT EXISTS market_origins(
  id TEXT NOT NULL REFERENCES market_media(id) ON DELETE CASCADE,
  platform TEXT NOT NULL, listing_id TEXT NOT NULL, role TEXT NOT NULL,
  source_key TEXT NOT NULL, last_seen REAL NOT NULL,
  PRIMARY KEY(id,platform,listing_id,role,source_key)
);
CREATE INDEX IF NOT EXISTS market_listing ON market_origins(platform,listing_id,role,id);
CREATE TABLE IF NOT EXISTS catalog_products(
  platform TEXT NOT NULL, listing_id TEXT NOT NULL, product_id TEXT NOT NULL, sku_id TEXT,
  category TEXT NOT NULL, title TEXT NOT NULL, brand TEXT NOT NULL, source TEXT NOT NULL,
  license TEXT NOT NULL, PRIMARY KEY(platform,listing_id)
);
CREATE TRIGGER IF NOT EXISTS catalog_prune AFTER DELETE ON market_origins
WHEN NOT EXISTS (SELECT 1 FROM market_origins
                 WHERE platform=OLD.platform AND listing_id=OLD.listing_id)
BEGIN
  DELETE FROM catalog_products WHERE platform=OLD.platform AND listing_id=OLD.listing_id;
END;
"""
LEASE = 120
MAX_ATTEMPTS = 3


class MarketQueue:
    def __init__(self, index: SQLiteVectorIndex):
        self.index = index

    def _find(self, db, item, *, same_product_main=False):
        space = "subject" if same_product_main else item.asset.space
        if not same_product_main:
            exact = db.execute(
                "SELECT id FROM market_media WHERE space=? AND digest=?", (space, item.digest)
            ).fetchone()
            if exact:
                return exact[0]
        # 先按宽高比缩小范围，再比较小图。颜色也参与判断，避免合并不同配色的 SKU。
        signature = np.frombuffer(item.signature, dtype=np.uint8).astype(np.int16)
        query = """SELECT id,signature FROM market_media WHERE space=?
                   AND ratio BETWEEN ? AND ? AND state!='rejected'"""
        params = [space, item.ratio / 1.03, item.ratio * 1.03]
        if same_product_main:
            query += """ AND id IN (SELECT id FROM market_origins
                           WHERE platform=? AND listing_id=? AND role='主图')"""
            params.extend([item.product.platform, item.product.listing_id])
        rows = db.execute(query + " ORDER BY id", params)
        for ident, blob in rows:
            if len(blob) != len(item.signature):
                continue
            delta = np.abs(signature - np.frombuffer(blob, dtype=np.uint8))
            if delta.mean() <= 3 and (delta > 20).mean() < 0.015:
                return ident
        return None

    def stage(self, item: Candidate):
        asset = item.asset
        with self.index.connect(write=True) as db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            p = item.product
            if asset.space == "design":
                main = self._find(db, item, same_product_main=True)
                if main:
                    return main, "duplicate"
            ident = self._find(db, item)
            if not ident:
                ident = asset.asset_id
                db.execute(
                    """INSERT INTO market_media
                    (id,space,product_id,category,title,digest,signature,ratio,png,state,updated)
                    VALUES(?,?,?,?,?,?,?,?,?,'pending',?)""",
                    (
                        ident,
                        asset.space,
                        asset.product_id,
                        asset.category,
                        asset.title,
                        item.digest,
                        item.signature,
                        item.ratio,
                        item.png,
                        now,
                    ),
                )
            # 多个店铺或规格可共用一个向量，仍分别保存其商品档案及素材来源。
            db.execute(
                """INSERT INTO catalog_products
                (platform,listing_id,product_id,sku_id,category,title,brand,source,license)
                VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(platform,listing_id) DO UPDATE SET
                    brand=COALESCE(NULLIF(excluded.brand,''),catalog_products.brand),
                    source=COALESCE(NULLIF(excluded.source,''),catalog_products.source),
                    license=COALESCE(NULLIF(excluded.license,''),catalog_products.license)""",
                (
                    p.platform,
                    p.listing_id,
                    p.product_id,
                    p.sku_id,
                    p.kind,
                    p.title,
                    p.brand,
                    p.source,
                    p.license,
                ),
            )
            db.execute(
                """INSERT INTO market_origins VALUES(?,?,?,?,?,?)
                        ON CONFLICT DO UPDATE SET last_seen=excluded.last_seen""",
                (ident, p.platform, p.listing_id, item.role, item.source_key, now),
            )
            state, attempts, lease = db.execute(
                "SELECT state,attempts,lease_until FROM market_media WHERE id=?", (ident,)
            ).fetchone()
            if state == "ready":
                return ident, "duplicate"
            if state == "rejected":
                return ident, "filtered"
            if state == "running" and lease > now:
                return ident, "pending"
            if state == "failed" and attempts >= MAX_ATTEMPTS:
                return ident, "failed"
            return ident, "queued"

    def claim(self, ident: str):
        # 耗时的抠图和编码均在事务之外完成。令牌防止过期任务覆盖新结果。
        with self.index.connect(write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            token = uuid4().hex
            row = db.execute(
                """UPDATE market_media SET state='running',token=?,lease_until=?,
                    attempts=attempts+1,updated=? WHERE id=? AND
                    (state='pending' OR (state='running' AND lease_until<=?) OR
                    (state='failed' AND attempts<?))
                    RETURNING space,product_id,category,title,png""",
                (token, now + LEASE, now, ident, now, MAX_ATTEMPTS),
            ).fetchone()
            if row:
                return Work(token, Asset(row[0], ident, *row[1:4]), row[4])
        return None

    def publish(self, work: Work, vectors: Vectors, jpeg: bytes):
        with self.index.connect(write=True) as db:
            changed = db.execute(
                """UPDATE market_media SET state='ready',png=NULL,reason=NULL,
                token=NULL,lease_until=0,updated=? WHERE id=? AND token=? AND state='running'""",
                (time.time(), work.asset.asset_id, work.token),
            )
            if not changed.rowcount:
                return False
            self.index.write_asset(db, work.asset, vectors, jpeg)
        return True

    def fail(self, work: Work, reason: str, *, rejected: bool = False):
        with self.index.connect(write=True) as db:
            db.execute(
                """UPDATE market_media SET state=?,reason=?,token=NULL,lease_until=0,
                    png=CASE WHEN ? THEN NULL ELSE png END,updated=?
                    WHERE id=? AND token=? AND state='running'""",
                (
                    "rejected" if rejected else "failed",
                    reason,
                    rejected,
                    time.time(),
                    work.asset.asset_id,
                    work.token,
                ),
            )

    def exists(self):
        if not self.index.path.is_file():
            return False
        with self.index.connect() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='market_media' AND type='table'"
                ).fetchone()
            )

    def status(self):
        if not self.exists():
            return {"jobs": {}, "origins": 0}
        with self.index.connect() as db:
            return {
                "jobs": dict(db.execute("SELECT state,count(*) FROM market_media GROUP BY state")),
                "origins": db.execute("SELECT count(*) FROM market_origins").fetchone()[0],
            }

    def recent(self, limit=30):
        if not self.exists():
            return []
        with self.index.connect() as db:
            rows = db.execute(
                """SELECT id,space,platform,listing_id,role,category,state,attempts,reason
                FROM market_origins JOIN market_media USING(id) ORDER BY last_seen DESC LIMIT ?""",
                (limit,),
            )
            fields = [d[0] for d in rows.description]
            return [dict(zip(fields, row, strict=True)) for row in rows]

    def recover(self, limit=30):
        """管理员显式重试本地失败任务和中断的租约，不重新下载。"""
        if not self.exists():
            return []
        with self.index.connect(write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                """SELECT id FROM market_media WHERE state IN ('pending','failed')
                       OR (state='running' AND lease_until<=?) ORDER BY updated LIMIT ?""",
                (time.time(), limit),
            ).fetchall()
            db.executemany(
                """UPDATE market_media SET state='pending',token=NULL,
                lease_until=0,attempts=0 WHERE id=?""",
                rows,
            )
            return [ident for (ident,) in rows]
