"""P0. Exercise production ASGI, Redis, Worker processes and exports with no external providers."""

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import platform
import shutil
import sqlite3
import subprocess
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from redis import RedisError

from app.infrastructure.config import ASSETS, ROOT, QueueConfig, Settings
from app.infrastructure.inference.host import Host
from app.infrastructure.observability.tracing import TraceConfig
from app.infrastructure.queue.streams import GROUP, Streams
from app.launch import halt, start_redis
from app.worker import Worker

from .performance_evidence import audit
from .performance_report import render

HERE = Path(__file__).resolve().parent
INDEX_FILES = (
    "visual-library.sqlite3",
    "semantic-v1.npz",
    "multichannel-v1.npz",
    "design-ocr-v1.json",
)
PHOTO = ASSETS / "headphones.png"
PROMPT = "请参考本地双库，给这款头戴式耳机做一套商品图"
LEASE = 3


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def wait_for(fn, timeout=60, interval=0.03):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if value := fn():
            return value
        time.sleep(interval)
    raise TimeoutError(fn.__name__)


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def snapshot(data):
    """Never open the application DB. Refuse an active WAL and changing input files."""
    src = ROOT / "runtime"
    gallery = src / INDEX_FILES[0]
    wal = Path(str(gallery) + "-wal")

    def fingerprint():
        check(not wal.exists() or not wal.stat().st_size, "图库仍有 WAL，请等写入结束后再测")
        return {name: digest(src / name) for name in INDEX_FILES}

    before = fingerprint()
    for name in INDEX_FILES:
        shutil.copyfile(src / name, data / name)
    check(
        before == fingerprint() == {name: digest(data / name) for name in INDEX_FILES}, "图库变动"
    )
    with closing(sqlite3.connect(data / gallery.name)) as db:
        counts = dict(db.execute("SELECT space,count(*) FROM media GROUP BY space"))
        check(db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "图库副本损坏")
    return {"sha256": before, "counts": counts}


def serve(cfg):
    Worker(cfg).serve()


@contextmanager
def consumers(cfg, count):
    processes = []
    try:
        for _ in range(count):
            process = mp.get_context("spawn").Process(target=serve, args=(cfg,))
            process.start()
            processes.append(process)
        yield processes
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            p.join(8)
            if p.is_alive():
                p.kill()
                p.join()
            p.close()


@contextmanager
def redis_instance(cfg):
    check(not cfg.queue.url and not cfg.queue.cluster, "只允许私有套接字")
    bus = Streams(cfg)
    proc = start_redis(cfg)
    try:

        def ready():
            check(proc.poll() is None, "临时 Redis 无法启动")
            try:
                bus.setup()
                return True
            except RedisError:
                return False

        wait_for(ready, 10)
        yield bus
    finally:
        bus.client.close()
        halt(proc)


def submit(client, photo):
    files = {"image": ("sample.png", photo, "image/png")} if photo else {}
    fields = {
        "chat_model_id": "local",
        "image_model_id": "local",
        "search_mode": "local" if photo else "off",
        "message": PROMPT if photo else "你好",
    }
    start = time.time()
    response = client.post("/api/runs", data=fields, files=files)
    end = time.time()
    check(response.status_code == 202, f"提交失败 HTTP {response.status_code}")
    turn = response.json()["turns"][0]
    return {
        "key": turn["run"]["id"],
        "thread": response.json()["id"],
        "trace": response.headers["x-trace-id"],
        "start": start,
        "submit_ms": round(1000 * (end - start), 2),
    }


def ledger(cfg):
    return sqlite3.connect(f"file:{cfg.data}/studio.sqlite3?mode=ro", uri=True, timeout=10)


def pending(bus):
    return bus.client.xpending(bus.stream, GROUP)["pending"]


def drained(bus):
    return bus.client.xlen(bus.stream) == 0 and not pending(bus) and not bus.client.hlen(bus.index)


def completed(cfg, jobs, bus):
    with closing(ledger(cfg)) as db:

        def terminal():
            rows = [
                db.execute(
                    "SELECT state,attempt,settled FROM queue_tasks WHERE id=?", (j["key"],)
                ).fetchone()
                for j in jobs
            ]
            check(all(r and r[0] != "failed" for r in rows), f"任务失败 {rows}")
            if all(r[0] == "done" for r in rows) and drained(bus):
                return rows

        rows = wait_for(terminal, 120 * len(jobs))
        for job, (_, attempt, end) in zip(jobs, rows, strict=True):
            job.update(attempt=attempt, end=end)
    check(not bus.client.xlen(bus.dead), "存在死信")


def spans(cfg):
    return [json.loads(line) for line in (cfg.data / "traces/spans.jsonl").read_text().splitlines()]


def verify_zip(client, key):
    start = time.monotonic()
    res = client.get(f"/api/jobs/{key}/download")
    took = round((time.monotonic() - start) * 1000, 2)
    check(res.status_code == 200, "下载失败")
    with zipfile.ZipFile(io.BytesIO(res.content)) as z:
        names = [n for n in z.namelist() if n.endswith(".jpg")]
        check(len(set(names)) == len(names) == 4 and z.testzip() is None, "不完整的压缩包")
        check(len(json.loads(z.read("设计方案.json"))["shots"]) == 4, "方案异常")
        for name in names:
            with Image.open(io.BytesIO(z.read(name))) as image:
                image.load()
                check(image.size == (1600, 1600) and image.format == "JPEG", "图像规格错误")
    return took


def evidence(client, cfg, jobs, photo):
    traces = spans(cfg)
    samples = []
    origin = min(j["start"] for j in jobs)
    for j in jobs:
        turn = client.get("/api/threads/" + j["thread"]).json()["turns"][0]
        run = turn["run"]
        check(run["id"] == j["key"] and run["state"] == "done" and turn["answer"], "对话未完成")
        trace = [s for s in traces if s["trace_id"] == j["trace"]]
        queue = [s for s in trace if s["name"] == "queue.execute"]
        check(len(queue) == 1 and queue[0]["status"] != "ERROR", "缺少完整的执行链路")
        q = queue[0]
        durations = {s["name"]: s["ms"] for s in trace if s["name"].startswith("tool.")}
        counts = Counter(s["name"] for s in trace)
        audit = run["execution"]
        check(audit["requests"] == 0 and not audit["calls"], "必须使用离线路由")
        sample = {
            "offset_ms": round((j["start"] - origin) * 1000, 2),
            "execute_at_ms": round((q["start_ns"] / 1e9 - origin) * 1000, 2),
            "submit_ms": j["submit_ms"],
            "total_ms": round((j["end"] - j["start"]) * 1000, 2),
            "age_ms": q["attributes"]["mopian.age_ms"],
            "execute_ms": q["ms"],
            "attempt": j["attempt"],
            "requests": audit["requests"],
            "tokens": audit["confirmed_tokens"],
            "tools": durations,
            "decisions": [r["code"] for r in audit.get("planning", [])],
            "inference_fallbacks": sum(
                bool(s["attributes"].get("mopian.fallback"))
                for s in trace
                if s["name"] == "inference.call"
            ),
            "gallery_cache": [
                [s["attributes"]["mopian.hits"], s["attributes"]["mopian.items"]]
                for s in trace
                if s["name"] == "inference.gallery"
            ],
        }
        if photo:
            check(turn["job"]["id"] == j["key"] and turn["job"]["state"] == "done", "作品未提交")
            check(
                counts["render.execute"] == 1
                and counts["design.direct_shots"] == 1
                and not counts["design.generate_plate"],
                f"离线分镜或渲染次数异常 {counts}",
            )
            sample.update(
                download_ms=verify_zip(client, j["key"]),
                jpg=4,
                selected_references=len(
                    (turn["job"]["plan"].get("references") or {}).get("samples", [])
                ),
                composed=[
                    s["attributes"]["mopian.role"]
                    for s in trace
                    if s["name"] in {"design.compose_candidates", "design.compose_white"}
                ],
            )
        samples.append(sample)
    return samples


def batch(client, cfg, bus, n, photo, repeat):
    workers = cfg.queue.workers
    with consumers(cfg, workers):
        wait_for(lambda: bus.live_workers() == workers)
        with ThreadPoolExecutor(max_workers=min(n, 8)) as pool:
            jobs = list(pool.map(lambda _: submit(client, photo), range(n)))
        completed(cfg, jobs, bus)
        seconds = max(j["end"] for j in jobs) - min(j["start"] for j in jobs)
    check(len({j["key"] for j in jobs}) == n, "任务 ID 重复")
    return {
        "profile": "set" if photo else "chat",
        "workers": workers,
        "repeat": repeat,
        "seconds": round(seconds, 5),
        "pending": pending(bus),
        "samples": evidence(client, cfg, jobs, photo),
    }


def takeover(client, cfg, bus, photo):
    """Kill only the Worker owned by this test, after a durable design checkpoint."""
    with consumers(cfg, 1) as victims:
        wait_for(lambda: bus.live_workers() == 1)
        job = submit(client, photo)
        with closing(ledger(cfg)) as db:

            def durable():
                return db.execute(
                    """SELECT step FROM queue_checkpoints WHERE task=?
                    AND slot='design' AND step IN ('场景海报','白底主图','卖点展示','细节特写')""",
                    (job["key"],),
                ).fetchone()

            step = wait_for(durable, interval=0.01)[0]
            check(pending(bus) == 1, "故障前必须有一条待确认消息")
            start = time.monotonic()
            victims[0].kill()
            victims[0].join(5)
            check(victims[0].exitcode == -9, "未能注入 SIGKILL")
            with consumers(cfg, 1):

                def claimed():
                    return (
                        db.execute(
                            "SELECT attempt FROM queue_tasks WHERE id=?", (job["key"],)
                        ).fetchone()[0]
                        == 2
                    )

                wait_for(claimed, 30)
                claimed_ms = (time.monotonic() - start) * 1000
                completed(cfg, [job], bus)
                recovered_ms = (time.monotonic() - start) * 1000
            check(
                db.execute(
                    "SELECT count(*) FROM jobs WHERE id=? AND state='done'", (job["key"],)
                ).fetchone()[0]
                == 1,
                "发布次数异常",
            )
    sample = evidence(client, cfg, [job], True)[0]
    names = Counter(s["name"] for s in spans(cfg) if s["trace_id"] == job["trace"])
    observed = {
        key: names[key]
        for key in (
            "tool.inspect_product",
            "tool.search_subjects",
            "tool.search_designs",
            "tool.analyze_references",
            "design.direct_shots",
        )
    }
    check(all(n == 1 for n in observed.values()), f"恢复步骤异常 {observed} {names}")
    return {
        "checkpoint": step,
        "claim_ms": round(claimed_ms, 1),
        "recovery_ms": round(recovered_ms, 1),
        "pending_before": 1,
        "pending_after": pending(bus),
        "counts": observed,
        "sample": sample,
    }


def restart(client, cfg):
    with redis_instance(cfg) as bus:
        job = submit(client, None)
        messages = bus.client.xrange(bus.stream)
        check(len(messages) == 1 and messages[0][1] == {"id": job["key"]}, "未入队")
        start = time.monotonic()
    with redis_instance(cfg) as bus:
        check(bus.client.xrange(bus.stream) == messages, "AOF 消息未原样恢复")
        reload_ms = (time.monotonic() - start) * 1000
        with consumers(cfg, 1):
            completed(cfg, [job], bus)
        return {
            "reload_ms": round(reload_ms, 1),
            "same_message": True,
            "pending_after": pending(bus),
            "sample": evidence(client, cfg, [job], False)[0],
        }


def run(args, out, host=None):
    from app.presentation.server import create_app

    photo = PHOTO.read_bytes()

    def git(*flags):
        return subprocess.check_output(["git", *flags], cwd=ROOT, text=True).strip()

    def source_fingerprint():
        entries = [
            (str(p.relative_to(ROOT)), digest(p)) for p in sorted((ROOT / "app").rglob("*.py"))
        ]
        return hashlib.sha256(json.dumps(entries).encode()).hexdigest()

    report = {
        "schema": 1,
        "source_sha256": source_fingerprint(),
        "started": datetime.now(UTC).isoformat(),
        "git": git("rev-parse", "HEAD"),
        "app_tree": git("rev-parse", "HEAD:app"),
        "runner": digest(Path(__file__)),
        "python": platform.python_version(),
        "system": platform.system(),
        "arch": platform.machine(),
        "cpus": os.cpu_count(),
        "lease": LEASE,
        "photo": digest(PHOTO),
        "prompt": PROMPT,
        "batches": [],
    }

    def write():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(out)

    with tempfile.TemporaryDirectory(prefix="mp-p0-", dir="/tmp") as root:
        data = Path(root)
        report["gallery"] = snapshot(data)
        cfg = Settings(
            data=data,
            tracing=TraceConfig(local=True),
            queue=QueueConfig(backend="redis", lease=LEASE, timeout=120),
        )
        with TestClient(create_app(cfg)) as client:
            with redis_instance(cfg) as bus:
                report["redis"] = bus.client.info("server")["redis_version"]
                report["takeover"] = takeover(client, cfg, bus, photo)
                print("takeover", report["takeover"], flush=True)
                write()
            report["restart"] = restart(client, cfg)
            print("restart", report["restart"], flush=True)
            write()
            for rep in range(args.rounds):
                for size, image in [(args.chats, None), (args.sets, photo)]:
                    for w in [1, 2, 4] if rep % 2 == 0 else [4, 2, 1]:
                        workers = replace(cfg, queue=cfg.queue.model_copy(update={"workers": w}))
                        with redis_instance(workers) as bus:
                            result = batch(client, workers, bus, size, image, rep + 1)
                        report["batches"].append(result)
                        print(
                            rep + 1,
                            w,
                            result["profile"],
                            result["seconds"],
                            result["samples"][0],
                            flush=True,
                        )
                        write()
        report["verification"] = audit(data, 1 + args.sets * args.rounds * 3)
    if host:
        report["inference"] = host.stats()
    check(source_fingerprint() == report["source_sha256"], "计时期间应用代码已改变")
    report["finished"] = datetime.now(UTC).isoformat()
    write()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--chats", type=int, default=16)
    parser.add_argument("--sets", type=int, default=8)
    parser.add_argument("--legacy-process", action="store_true", help="不启动常驻模型进程")
    args = parser.parse_args()
    check(
        1 <= args.rounds <= 4 and 1 <= args.chats <= 24 and 1 <= args.sets <= 24,
        "轮数 1–4，每批 1–24 条",
    )
    for key in list(os.environ):
        if key.startswith("STUDIO_"):
            del os.environ[key]
    os.environ.update(PYTHON_DOTENV_DISABLED="1", STUDIO_SHOPPING="0", STUDIO_TRACE_EXPORT="off")
    out = HERE / "runs" / ("p0-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    print(out, flush=True)
    path = out / "performance.json"
    os.environ.pop("MOPIAN_INTERNAL_INFERENCE_SOCKET", None)
    if args.legacy_process:
        run(args, path)
    else:
        with Host() as host:
            run(args, path, host)
    page = out / "report.html"
    page.write_text(render(path))
    print(page)


if __name__ == "__main__":
    main()
