"""租约内原子保存断点。仅支持列出的业务类型，禁止反序列化可执行对象。"""

import hashlib
import io
import json
from dataclasses import fields
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from app.application.memory.selector import Recall
from app.application.retrieval.research import Candidates
from app.domain.catalog.discovery import SearchTerms
from app.domain.design.models import Concept, DesignPlan, Profile, StudioError
from app.domain.execution import ModelCall
from app.domain.retrieval.references import IngestionReport, PlatformReport, Product, Study
from app.domain.retrieval.visual import Asset, Hit
from app.domain.session.chat import Direction
from app.domain.session.memory import Rules
from app.infrastructure.queue.task_state import check_lease, clock
from app.infrastructure.vector.candidate_match import Match

MODELS = {
    cls.__name__: cls
    for cls in (
        Concept,
        DesignPlan,
        Profile,
        Study,
        SearchTerms,
        Direction,
        Rules,
        PlatformReport,
        IngestionReport,
        ModelCall,
    )
}
RECORDS = {cls.__name__: cls for cls in (Candidates, Product, Recall, Match, Asset, Hit)}
INVALID = "断点校验失败，为避免重复调用已中止本轮。"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Encoder:
    def __init__(self):
        self.blobs = {}

    def blob(self, body):
        key = digest(body)
        self.blobs[key] = body
        return key

    def encode(self, obj):
        name = type(obj).__name__
        if MODELS.get(name) is type(obj):
            return ["model", name, obj.model_dump_json()]
        if RECORDS.get(name) is type(obj):
            return [
                "record",
                name,
                {f.name: self.encode(getattr(obj, f.name)) for f in fields(obj)},
            ]
        if isinstance(obj, Image.Image):
            buf = io.BytesIO()
            obj.save(buf, "PNG", compress_level=2)
            return ["image", self.blob(buf.getvalue())]
        if isinstance(obj, bytes):
            return ["bytes", self.blob(obj)]
        if isinstance(obj, np.ndarray):
            return ["vector", obj.astype("float32").tolist()]
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, dict):
            return ["map", [[self.encode(k), self.encode(v)] for k, v in obj.items()]]
        if isinstance(obj, (list, tuple, set)):
            return [name, [self.encode(v) for v in obj]]
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        raise TypeError(f"不支持的断点类型 {name}")


def decode(obj, blob):
    if not isinstance(obj, list):
        return obj
    tag, data, *rest = obj
    if tag == "model":
        return MODELS[data].model_validate_json(rest[0])
    if tag == "record":
        return RECORDS[data](**{k: decode(v, blob) for k, v in rest[0].items()})
    if tag == "image":
        with Image.open(io.BytesIO(blob(data))) as src:
            return src.copy()
    if tag == "bytes":
        return blob(data)
    if tag == "vector":
        return np.asarray(data, dtype="float32")
    if tag == "map":
        return {decode(k, blob): decode(v, blob) for k, v in data}
    return {"tuple": tuple, "list": list, "set": set}[tag](decode(v, blob) for v in data)


class Checkpoints:
    def __init__(self, store, key):
        self.store, self.key = store, key
        self.phase = "start"
        self.calls = {}
        self.lock = Lock()
        self.files = {}

    def save(self, run, slot, step, state, folder=None, *, completed=False):
        enc = Encoder()
        files = {}
        if folder:
            for f in folder.iterdir():
                if (
                    f.name in {"input.png", "mask.png"}
                    or f.suffix not in {".jpg", ".png", ".webp"}
                    or f.is_symlink()
                    or not f.is_file()
                ):
                    continue
                stat = f.stat()
                stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                if self.files.get(f, (None,))[0] != stamp:
                    self.files[f] = (stamp, enc.blob(f.read_bytes()))
                files[f.name] = self.files[f][1]
        payload = dumps(
            {"v": 1, "files": files, "state": enc.encode(state), "run": enc.encode(run.snapshot())}
        )
        with self.store.session() as db:
            check_lease(db)
            db.executemany(
                "INSERT INTO queue_artifacts VALUES(?,?,?) ON DUPLICATE KEY UPDATE digest=digest"
                if self.store.shared
                else "INSERT OR IGNORE INTO queue_artifacts VALUES(?,?,?)",
                ((self.key, k, b) for k, b in enc.blobs.items()),
            )
            db.execute(
                "REPLACE INTO queue_checkpoints VALUES(?,?,?,?,?,?)",
                (self.key, slot, step, payload, digest(payload.encode()), clock(db)),
            )
            if completed:
                db.execute("UPDATE queue_tasks SET guarded=0 WHERE id=?", (self.key,))

    def load(self, run, slot, folder=None):
        with self.store.session() as db:
            row = db.execute(
                "SELECT data,digest FROM queue_checkpoints WHERE task=? AND slot=?",
                (self.key, slot),
            ).fetchone()
            if not row:
                return None

            def blob(code):
                item = db.execute(
                    "SELECT body FROM queue_artifacts WHERE task=? AND digest=?", (self.key, code)
                ).fetchone()
                if not item or digest(item[0]) != code:
                    raise StudioError(INVALID)
                return item[0]

            try:
                if digest(row[0].encode()) != row[1]:
                    raise StudioError(INVALID)
                data = json.loads(row[0])
                if data["v"] != 1:
                    raise StudioError(INVALID)
                for name, code in data["files"].items():
                    if not folder or Path(name).name != name or (folder / name).is_symlink():
                        raise StudioError(INVALID)
                    (folder / name).write_bytes(blob(code))
                state = decode(data["state"], blob)
                run.restore(decode(data["run"], blob))
                return state
            except (KeyError, ValueError, IndexError, TypeError, OSError) as exc:
                raise StudioError(INVALID) from exc

    def begin_call(self, endpoint, payload, label):
        """按任务、步骤及序号标识逻辑请求。请求改变或响应不确定时不允许重发。"""
        with self.lock:
            prefix = f"{self.phase}/{label}"
            index = self.calls.get(prefix, 0)
            self.calls[prefix] = index + 1
        slot = f"{prefix}/{index}"
        fp = digest(json.dumps([endpoint, payload], sort_keys=True, separators=(",", ":")).encode())
        with self.store.session() as db:
            check_lease(db)
            row = db.execute(
                "SELECT fingerprint,receipt,digest FROM queue_calls WHERE task=? AND slot=?",
                (self.key, slot),
            ).fetchone()
            if not row:
                db.execute(
                    "INSERT INTO queue_calls(task,slot,fingerprint) VALUES(?,?,?)",
                    (self.key, slot, fp),
                )
                return slot, None
            if row[0] != fp or not row[1] or digest(row[1]) != row[2]:
                raise StudioError("模型请求已变化或上次结果未确认，已阻止重复调用。")
            return slot, json.loads(row[1])

    def complete_call(self, slot, body, call):
        # 仅保留解析结果所需的字段，去掉推理正文、供应商调试字段及临时连接。
        if isinstance(body.get("choices"), list):
            choices = []
            for choice in body["choices"][:1]:
                if not isinstance(choice, dict):
                    continue
                msg = choice.get("message")
                if not isinstance(msg, dict):
                    continue
                fields = {
                    k: msg[k]
                    for k in ("tool_calls", "function_call", "refusal", "content")
                    if k in msg
                }
                choices.append({"finish_reason": choice.get("finish_reason"), "message": fields})
            body = {"choices": choices, "usage": body.get("usage")}
        raw = dumps({"body": body, "call": call.model_dump(mode="json")}).encode()
        with self.store.session() as db:
            check_lease(db)
            if (
                db.execute(
                    """UPDATE queue_calls SET receipt=?,digest=?
               WHERE task=? AND slot=? AND receipt IS NULL""",
                    (raw, digest(raw), self.key, slot),
                ).rowcount
                != 1
            ):
                raise StudioError(INVALID)
