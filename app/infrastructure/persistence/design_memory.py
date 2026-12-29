"""每个浏览器独立的本地记忆文档。仅在明确保存时建库，写入串行且校验版本。"""

import secrets
import sqlite3
from contextlib import closing, contextmanager

from app.domain.session.memory import Conflict, Memory
from app.infrastructure.queue.task_state import check_lease, guard_external, lock


class SQLiteDesignMemory:
    storage_errors = (sqlite3.Error,)

    def __init__(self, data):
        self.path = data.resolve() / "design-memory.sqlite3"

    @staticmethod
    def _load(db, owner):
        row = db.execute("SELECT content FROM profiles WHERE owner=?", (owner,)).fetchone()
        return Memory.model_validate_json(row[0]) if row else Memory()

    def read(self, owner):
        if not owner or not self.path.is_file():
            return Memory()
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            return self._load(db, owner)

    @contextmanager
    def writing(self):
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS profiles(owner TEXT PRIMARY KEY, content TEXT NOT NULL)"
            )
            lock(db)
            yield db

    def change(self, owner, revision, edit):
        guard_external()
        if not owner:
            raise Conflict("请允许本站使用 Cookie，再保存设计记忆。")
        with self.writing() as db:
            previous = self._load(db, owner)
            if previous.revision != revision:
                raise Conflict("记忆已在其他页面更改，请刷新后重试。")
            if edit is None:
                db.execute("DELETE FROM profiles WHERE owner=?", (owner,))
                return Memory()
            updated = edit(previous)
            updated.revision = secrets.randbelow(2**52 - 1) + 1
            db.execute("REPLACE INTO profiles VALUES(?, ?)", (owner, updated.model_dump_json()))
            return updated


class SharedDesignMemory(SQLiteDesignMemory):
    def __init__(self, store):
        self.store = store

    def read(self, owner):
        if not owner:
            return Memory()
        with self.store.session() as db:
            return self._load(db, owner)

    @contextmanager
    def writing(self):
        with self.store.session() as db:
            lock(db)
            check_lease(db)
            yield db
