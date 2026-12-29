"""Own a node-local inference process without sharing credentials or serving TCP."""

import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .client import ENV, request


class Host:
    def __init__(self):
        self.process = None
        self.temp = None
        self.previous = os.environ.get(ENV)
        self.restart_at = 0

    def __enter__(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mp-infer-", dir="/tmp")
        self.path = str(Path(self.temp.name) / "model.sock")
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        os.environ[ENV] = self.path
        return self

    def start(self):
        def option(name, default, lo, hi):
            n = int(os.getenv("STUDIO_INFERENCE_" + name, str(default)))
            if not lo <= n <= hi:
                raise ValueError(f"STUDIO_INFERENCE_{name} 超出范围 {lo}–{hi}")
            return str(n)

        args = [
            option("WINDOW_MS", 7, 0, 50),
            option("BATCH", 8, 1, 16),
            option("CACHE_MB", 32, 0, 256),
        ]
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "app.infrastructure.inference.server", self.path, *args],
            stdin=subprocess.PIPE,
            start_new_session=True,
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHON_DOTENV_DISABLED": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
        )
        end = time.monotonic() + 15
        while self.process.poll() is None and time.monotonic() < end:
            try:
                self.stats()
                return
            except OSError:
                time.sleep(0.06)
        raise RuntimeError("无法启动本机推理进程")

    def stats(self):
        return request(self.path, {"op": "stats"}, timeout=5)[0]

    def supervise(self):
        if self.process.poll() is None or time.monotonic() < self.restart_at:
            return
        self.restart_at = time.monotonic() + 10
        self.process.stdin.close()
        Path(self.path).unlink(missing_ok=True)
        try:
            self.start()
        except (OSError, RuntimeError):
            logging.getLogger(__name__).warning("推理进程重启失败，将回退至任务进程")

    def close(self):
        if self.previous is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = self.previous
        if self.process:
            self.process.stdin.close()
            try:
                self.process.wait(3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.temp:
            self.temp.cleanup()

    def __exit__(self, *_):
        self.close()
