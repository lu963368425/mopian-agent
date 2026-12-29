"""进程内唤醒与跨进程 SQLite 事件回放。"""

import asyncio
import json
from collections import defaultdict
from threading import Lock

from app.infrastructure.queue.task_ledger import Ledger
from app.infrastructure.queue.task_state import check_lease, in_attempt


class RunJournal:
    def __init__(self, store):
        self.store = store
        self.cross_process = False
        self.lock = Lock()
        self.listeners = defaultdict(set)
        if store.shared:
            return
        with store.session() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS runs(
                id TEXT PRIMARY KEY, turn_seq INTEGER UNIQUE NOT NULL,
                state TEXT NOT NULL, snapshot TEXT NOT NULL)""")
            interrupted = db.execute("""SELECT * FROM runs WHERE state='running'
                AND NOT EXISTS (SELECT 1 FROM queue_tasks WHERE id=runs.id)""").fetchall()
            for row in interrupted:
                run = json.loads(row["snapshot"])
                run["state"] = "failed"
                events = run["events"]
                detail = "服务已重启，本轮中断。请重新发送。"
                if events[-1]["type"] in ("TOOL_CALL_START", "TOOL_CALL_PROGRESS"):
                    events.append(
                        {
                            **events[-1],
                            "seq": len(events) + 1,
                            "type": "TOOL_CALL_RESULT",
                            "status": "failed",
                            "detail": detail,
                        }
                    )
                events.append({"seq": len(events) + 1, "type": "RUN_ERROR", "detail": detail})
                db.execute(
                    "UPDATE runs SET state='failed',snapshot=? WHERE id=?",
                    (json.dumps(run, ensure_ascii=False), row["id"]),
                )

    def publish(self, trace):
        with self.store.session() as db:
            check_lease(db)
            db.execute(
                """INSERT INTO runs VALUES(?,?,?,?) AS new
                ON DUPLICATE KEY UPDATE state=new.state,snapshot=new.snapshot"""
                if self.store.shared
                else """INSERT INTO runs VALUES(?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET state=excluded.state,snapshot=excluded.snapshot""",
                (
                    trace.id,
                    trace.seq,
                    trace.state,
                    json.dumps(trace.snapshot(), ensure_ascii=False),
                ),
            )
            # 最终事件可见时，同一对话必须已允许下一轮提交。
            if in_attempt() and trace.state == "done":
                Ledger.finish(db, trace.id, "done", None)
        with self.lock:
            for loop, signal in self.listeners.get(trace.id, ()):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(signal.set)

    def read(self, run_id):
        with self.store.session() as db:
            row = db.execute("SELECT snapshot FROM runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(row["snapshot"]) if row else None

    async def stream(self, run_id, after):
        signal = asyncio.Event()
        listener = (asyncio.get_running_loop(), signal)
        with self.lock:
            self.listeners[run_id].add(listener)
        try:
            ticks = 0
            while True:
                signal.clear()
                run = await asyncio.to_thread(self.read, run_id)
                if run is None:
                    break  # 完成后的对话可能已经由另一页面删除。
                for event in run["events"][after:]:
                    after = event["seq"]
                    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                    yield f"id: {run_id}:{after}\ndata: {data}\n\n"
                if run["state"] != "running":
                    break
                try:
                    await asyncio.wait_for(
                        signal.wait(), timeout=0.25 if self.cross_process else 12
                    )
                except TimeoutError:
                    ticks += 1
                    if not self.cross_process or ticks % 48 == 0:
                        yield ": heartbeat\n\n"
        finally:
            with self.lock:
                self.listeners[run_id].discard(listener)
                if not self.listeners[run_id]:
                    del self.listeners[run_id]
