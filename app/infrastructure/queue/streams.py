"""Redis Streams 只运送任务 ID，持久化任务库是提交与恢复的依据。"""

import hashlib
import time
import uuid

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

GROUP = "workers"

# 任务库提交成功但投递失败、Redis 重启或多个 Worker 同时补投都走同一个入口。
PUBLISH = """
local old = redis.call('HGET', KEYS[2], ARGV[1])
if old and #redis.call('XRANGE',KEYS[1],old,old,'COUNT',1) > 0 then return old end
local id = redis.call('XADD',KEYS[1],'*','id',ARGV[1])
redis.call('HSET',KEYS[2],ARGV[1],id)
return id
"""
ACK = """
local pending = redis.call('XPENDING',KEYS[1],ARGV[1],ARGV[2],ARGV[2],1)
if #pending == 0 or pending[1][2] ~= ARGV[6] then return 0 end
if ARGV[4] ~= '' then
    redis.call('XADD',KEYS[3],'MAXLEN','~',1000,'*','id',ARGV[3],'reason',ARGV[4],'attempt',ARGV[5])
end
redis.call('XACK',KEYS[1],ARGV[1],ARGV[2])
redis.call('XDEL',KEYS[1],ARGV[2])
if redis.call('HGET',KEYS[2],ARGV[3]) == ARGV[2] then
    redis.call('HDEL',KEYS[2],ARGV[3])
end
return 1
"""


HEARTBEAT = """
local rows = redis.call('XPENDING',KEYS[1],ARGV[1],ARGV[3],ARGV[3],1)
if #rows == 0 or rows[1][2] ~= ARGV[2] then return 0 end
return redis.call('XCLAIM',KEYS[1],ARGV[1],ARGV[2],0,ARGV[3],'JUSTID')
"""


def socket_file(settings):
    return settings.data.resolve() / "redis" / "queue.sock"


class Streams:
    def __init__(self, settings, store_id=""):
        opts = {
            "decode_responses": True,
            "socket_timeout": 2,
            "socket_connect_timeout": 1,
            "retry": Retry(NoBackoff(), 0),
            "protocol": 2,
        }
        if settings.queue.url:
            self.client = redis.Redis.from_url(settings.queue.url, **opts)
        else:
            self.client = redis.Redis(unix_socket_path=str(socket_file(settings)), **opts)
        queue = settings.queue
        if queue.cluster and not store_id:
            from app.infrastructure.persistence.cluster_db import identity, session

            with session(queue) as db:
                store_id = identity(db, queue)
        scope = (
            f"cluster/{queue.cluster}/{store_id}" if queue.cluster else str(settings.data.resolve())
        )
        prefix = "mopian:{" + hashlib.sha256(scope.encode()).hexdigest()[:24] + "}:"
        self.stream, self.index, self.dead = (prefix + k for k in ("tasks", "index", "dead"))
        self.consumer = (queue.node + "." if queue.cluster else "") + uuid.uuid4().hex
        self.repair_key = prefix + "repair"
        self.busy = prefix + "busy"
        self.active = False
        self.workers = prefix + "workers"
        self.pulse_at = 0
        self.idle_ms = settings.queue.lease * 1000
        self.cursor = "0-0"

    def setup(self):
        try:
            self.client.xgroup_create(self.stream, GROUP, id="0-0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def publish(self, key):
        return self.client.eval(PUBLISH, 2, self.stream, self.index, key)

    def redis_time(self):
        seconds, micros = self.client.time()
        return seconds + micros / 1_000_000

    def pulse(self, active=None):
        if active is not None and self.active != active:
            self.active = active
            self.pulse_at = 0
        if time.monotonic() >= self.pulse_at:
            now = self.redis_time()
            with self.client.pipeline() as pipe:
                pipe.zremrangebyscore(self.workers, "-inf", now)
                pipe.zadd(self.workers, {self.consumer: now + self.idle_ms / 1000})
                pipe.expire(self.workers, self.idle_ms // 1000 + 1)
                pipe.zremrangebyscore(self.busy, "-inf", now)
                if self.active:
                    pipe.zadd(self.busy, {self.consumer: now + self.idle_ms / 1000})
                    pipe.expire(self.busy, self.idle_ms // 1000 + 1)
                else:
                    pipe.zrem(self.busy, self.consumer)
                pipe.execute()
            self.pulse_at = time.monotonic() + min(5, self.idle_ms / 3000)

    def live_workers(self):
        return self.client.zcount(self.workers, "(" + str(self.redis_time()), "+inf")

    def load(self):
        now = "(" + str(self.redis_time())
        with self.client.pipeline() as pipe:
            pipe.zrangebyscore(self.workers, now, "+inf")
            pipe.zrangebyscore(self.busy, now, "+inf")
            workers, busy = pipe.execute()
        active = set(busy)
        nodes = {}
        for worker in workers:
            node = nodes.setdefault(worker.split(".")[0], {"workers": 0, "busy": 0})
            node["workers"] += 1
            node["busy"] += int(worker in active)
        return nodes

    def disconnect(self):
        try:
            with self.client.pipeline() as pipe:
                pipe.zrem(self.workers, self.consumer)
                pipe.zrem(self.busy, self.consumer)
                pipe.execute()
        finally:
            self.client.close()

    def receive(self, block=400):
        result = self.client.xautoclaim(
            self.stream, GROUP, self.consumer, self.idle_ms, start_id=self.cursor, count=1
        )
        self.cursor, rows = result[:2]
        if not rows:
            messages = self.client.xreadgroup(
                GROUP, self.consumer, {self.stream: ">"}, count=1, block=block
            )
            if not messages:
                return None
            rows = messages[0][1]
        mid, fields = rows[0]
        return mid, fields["id"]

    def heartbeat(self, mid):
        self.client.eval(HEARTBEAT, 1, self.stream, GROUP, self.consumer, mid)

    def ack(self, mid, key, reason="", attempt=0):
        return self.client.eval(
            ACK,
            3,
            self.stream,
            self.index,
            self.dead,
            GROUP,
            mid,
            key,
            reason,
            attempt,
            self.consumer,
        )
