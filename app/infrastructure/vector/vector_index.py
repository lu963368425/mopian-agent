"""小规模双库。按版本读取同空间的单位向量，精确余弦检索，只加载入选缩略图。"""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from app.domain.design.models import StudioError
from app.domain.retrieval.visual import SPACES, Asset, Hit, Space, Vectors
from app.infrastructure.embedding.visual_encoder import DESIGN, KEYS, SUBJECT, VISION, validate

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    space TEXT NOT NULL CHECK(space IN ('subject','design')),
    id TEXT NOT NULL, product_id TEXT NOT NULL, category TEXT NOT NULL,
    title TEXT NOT NULL, demo INTEGER NOT NULL, jpeg BLOB NOT NULL,
    PRIMARY KEY(space,id)
);
CREATE INDEX IF NOT EXISTS media_filter ON media(space,demo,category);
CREATE TABLE IF NOT EXISTS embeddings (
    space TEXT NOT NULL, id TEXT NOT NULL, encoder TEXT NOT NULL, vector BLOB NOT NULL,
    PRIMARY KEY(space,id,encoder),
    FOREIGN KEY(space,id) REFERENCES media(space,id) ON DELETE CASCADE
);
"""


class SQLiteVectorIndex:
    def __init__(self, data: Path):
        self.path = data / "visual-library.sqlite3"

    @contextmanager
    def connect(self, write=False):
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch(mode=0o600, exist_ok=True)
        uri = self.path.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=3)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.executescript(SCHEMA)
            else:
                db.execute("BEGIN")
            yield db

    def counts(self):
        result = dict.fromkeys(SPACES, 0)
        if self.path.is_file():
            with self.connect() as db:
                result.update(db.execute("SELECT space, count(*) FROM media GROUP BY space"))
        return result

    def upsert(self, asset: Asset, vectors: Vectors, jpeg: bytes):
        with self.connect(write=True) as db:
            self.write_asset(db, asset, vectors, jpeg)

    @staticmethod
    def write_asset(db, asset: Asset, vectors: Vectors, jpeg: bytes):
        """在调用方事务内写入完整的缩略图与同版本向量。"""
        required = SUBJECT if asset.space == "subject" else DESIGN
        if (
            required not in vectors
            or not vectors.keys() <= KEYS.get(asset.space, set())
            or not jpeg
        ):
            raise StudioError("图片或索引版本不符合目标向量库。")
        for key, value in vectors.items():
            validate(key, value)
        db.execute("DELETE FROM media WHERE space=? AND id=?", (asset.space, asset.asset_id))
        db.execute(
            "INSERT INTO media VALUES (?,?,?,?,?,?,?)",
            (
                asset.space,
                asset.asset_id,
                asset.product_id,
                asset.category,
                asset.title,
                asset.demo,
                jpeg,
            ),
        )
        db.executemany(
            "INSERT INTO embeddings VALUES (?,?,?,?)",
            [
                (asset.space, asset.asset_id, key, value.astype("<f4").tobytes())
                for key, value in vectors.items()
            ],
        )

    def remove(self, space: Space, asset_id: str):
        if self.path.is_file():
            with self.connect(write=True) as db:
                db.execute("DELETE FROM media WHERE space=? AND id=?", (space, asset_id))
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_media'"
                ).fetchone():
                    db.execute("DELETE FROM market_media WHERE space=? AND id=?", (space, asset_id))

    def search(
        self,
        space: Space,
        vectors: Vectors,
        category: str,
        limit: int,
        minimum: float,
        *,
        same_category=False,
    ):
        if not self.path.is_file() or limit < 1:
            return []
        query = {k: v for k, v in vectors.items() if k in KEYS[space]}
        for key, value in query.items():
            validate(key, value)
        with self.connect() as db:
            demo = db.execute("SELECT min(demo) FROM media WHERE space=?", (space,)).fetchone()[0]
            # 正式设计允许跨品类借鉴。示例和主体均不得覆盖明确的其他品类。
            restrict = category if same_category or demo or space == "subject" else ""
            rows = db.execute(
                """SELECT m.id,m.product_id,m.category,m.title,e.encoder,e.vector
                 FROM media m JOIN embeddings e USING(space,id)
                 WHERE m.space=? AND m.demo=? AND (?='' OR m.category=?) ORDER BY m.id""",
                (space, demo, restrict, restrict),
            )
            assets = {}
            scores = {}
            for ident, product, kind, title, key, blob in rows:
                if key not in query:
                    continue
                try:
                    vector = np.frombuffer(blob, dtype="<f4")
                    validate(key, vector)
                except (ValueError, StudioError):
                    continue
                assets[ident] = Asset(space, ident, product, kind, title, bool(demo))
                scores.setdefault(key, {})[ident] = float(vector @ query[key])
            # 同一次排序只使用一个编码空间。部分记录未编码 Vision 时整批用可移植分量。
            key = DESIGN if space == "design" else SUBJECT
            if space == "subject" and scores.get(VISION, {}).keys() == assets.keys() and assets:
                key = VISION
            ranked = sorted(scores.get(key, {}).items(), key=lambda pair: -pair[1])
            hits = []
            seen = set()
            for ident, score in ranked:
                if score < minimum or len(hits) >= limit:
                    break
                asset = assets[ident]
                if space == "subject" and asset.product_id in seen:
                    continue
                jpeg = db.execute(
                    "SELECT jpeg FROM media WHERE space=? AND id=?", (space, ident)
                ).fetchone()[0]
                hits.append(Hit(asset, min(score, 1.0), jpeg, key))
                seen.add(asset.product_id)
            return hits
