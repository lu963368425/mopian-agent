"""每次尝试独占一个子进程。所有线程共用同一个租约令牌。"""

import time
from contextlib import contextmanager

_current = None


def init_tasks(db):
    db.execute("""CREATE TABLE IF NOT EXISTS queue_tasks(
        id TEXT PRIMARY KEY, thread TEXT, seq INTEGER, payload TEXT NOT NULL,
        state TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
        token TEXT, lease REAL NOT NULL DEFAULT 0, ready REAL NOT NULL DEFAULT 0,
        guarded INTEGER NOT NULL DEFAULT 0, reason TEXT, created REAL NOT NULL,
        settled REAL)""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS queue_thread ON queue_tasks(thread)
        WHERE state IN ('queued','running','retry')""")
    db.execute("CREATE INDEX IF NOT EXISTS queue_ready ON queue_tasks(state,ready,lease)")
    db.execute("""CREATE TABLE IF NOT EXISTS queue_inputs(
        task TEXT, role TEXT, body BLOB NOT NULL, PRIMARY KEY(task,role))""")
    db.execute("""CREATE TABLE IF NOT EXISTS queue_checkpoints(
        task TEXT, slot TEXT, step TEXT NOT NULL, data TEXT NOT NULL,
        digest TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(task,slot))""")
    db.execute("""CREATE TABLE IF NOT EXISTS queue_artifacts(
        task TEXT, digest TEXT, body BLOB NOT NULL, PRIMARY KEY(task,digest))""")
    db.execute("""CREATE TABLE IF NOT EXISTS queue_calls(
        task TEXT, slot TEXT, fingerprint TEXT NOT NULL, receipt BLOB, digest TEXT,
        PRIMARY KEY(task,slot))""")


@contextmanager
def attempt(store, key, token):
    from app.application.harness import resume
    from app.infrastructure.queue.checkpoints import Checkpoints

    global _current
    assert _current is None
    binding = resume.set(Checkpoints(store, key))
    _current = (store, key, token)
    try:
        yield
    finally:
        resume.reset(binding)
        _current = None


def in_attempt():
    return _current is not None


def clock(db):
    # 集群租约统一使用 MySQL 主库时钟，避免主机时钟偏差造成误接管。
    return db.now() if hasattr(db, "now") else time.time()


def lock(db, key=None):
    if hasattr(db, "lock"):
        db.lock(key)
    else:
        db.execute("BEGIN IMMEDIATE")


def check_lease(db):
    """和业务写入共用事务，拒绝旧 Worker 在接管后提交。"""
    if _current:
        _, key, token = _current
        lock(db, key)
        if not db.execute(
            "SELECT 1 FROM queue_tasks WHERE id=? AND token=? AND lease>? AND state='running'",
            (key, token, clock(db)),
        ).fetchone():
            raise RuntimeError("任务已失去执行权")


def guard_external():
    """付费请求或不可重放写入前提交标记，结果不确定时禁止整轮自动重试。"""
    if _current:
        store, key, _ = _current
        with store.session() as db:
            check_lease(db)
            db.execute("UPDATE queue_tasks SET guarded=1 WHERE id=?", (key,))
