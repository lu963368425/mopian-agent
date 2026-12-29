"""按商品先提交 MySQL，再发布双库。中途失败的链接由既有 mysql_sync 重放。"""

import io
from contextlib import closing
from dataclasses import replace

from app.infrastructure.persistence import mysql_catalog, mysql_sync
from app.infrastructure.queue.task_state import guard_external


class DiscoveryStore:
    def __init__(self, index):
        self.index = index

    def save(self, offer, product, frames):
        photos = []
        for position, frame in enumerate(frames, 1):
            content = frame.original
            if not content:
                # 长详情图可能仅部分切片通过筛选，不能经后续全量同步引入被拒的切片。
                buf = io.BytesIO()
                frame.image.save(buf, "PNG", compress_level=3)
                content = buf.getvalue()
            role = "main" if frame.role == "主图" else "detail"
            photos.append(mysql_catalog.photo(role, position, frame.url, content))
        guard_external()
        with closing(mysql_catalog.connect()) as db:
            mysql_catalog.save(db, replace(offer, product=product), photos)
        return [(product.key, photo.role, photo.digest.hex()) for photo in photos]

    def mark(self, key, state, ident):
        if state not in {"subject", "design", "duplicate", "filtered"}:
            return
        if key[1] == "detail" and (ident or "").startswith("market:subject:"):
            state = "filtered"
        mysql_sync.commit_image(self.index, key, [{"status": state, "asset_id": ident}])
