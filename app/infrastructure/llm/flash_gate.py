"""同一数据目录的 Worker 共享智谱视觉 Flash 的单个在途名额。"""

import math
import os
import time
from contextlib import contextmanager

from app.domain.design.models import ModelHTTPError, StudioError


@contextmanager
def flash_slot(data, budget):
    # 等待发生在请求预算和计费断点之前。文件只保存下一次允许调用的时间与连续限流次数。
    import fcntl

    data.mkdir(parents=True, exist_ok=True)
    path = data / ".glm-4.6v-flash.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as lock:
        start = time.monotonic()
        until = min(start + 12, budget.deadline)
        while True:
            budget.check_time()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise StudioError("视觉服务排队超时，本轮未发送请求。")
                time.sleep(0.15)
        try:
            state = lock.read(80).split()
            ready = float(state[0]) if state else 0
            streak = int(state[1]) if len(state) == 2 and ready + 60 > time.time() else 0
        except ValueError:
            ready = streak = 0
        if math.isfinite(ready):
            delay = ready - time.time()
            if delay > until - time.monotonic():
                raise StudioError("智谱视觉仍处于冷却期，本轮未发送请求。")
            if delay > 0:
                time.sleep(delay)
        budget.check_time()

        def defer(seconds, failures=0):
            lock.seek(0)
            lock.write(f"{time.time() + seconds} {failures}".encode("ascii"))
            lock.truncate()

        # 在途请求结束前不释放锁。不对当前调用做任何重发。
        defer(2)
        try:
            yield round((time.monotonic() - start) * 1000)
        except ModelHTTPError as error:
            if error.status == 429:
                # 不重发未知状态。与业务端重试共用绝对时间，遵守更长的 Retry-After。
                streak = min(4, max(0, streak) + 1)
                fallback = (2, 6, 12, 30)[streak - 1] if error.code in {"1302", "1305"} else 60
                defer(max(fallback, error.retry_after), streak)
            raise
