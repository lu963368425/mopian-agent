"""python -m app.cluster init | check。只在显式 init 时创建共享表。"""

import argparse

from redis import RedisError

from app.domain.design.models import StudioError
from app.infrastructure.config import Settings
from app.infrastructure.persistence.cluster_db import identity, initialize, session
from app.infrastructure.queue.streams import Streams


def check(cfg):
    if not cfg.queue.cluster:
        raise StudioError("未配置墨片分布式集群。")
    with session(cfg.queue) as db:
        scope = identity(db, cfg.queue)
        if db.execute("SELECT @@max_allowed_packet").fetchone()[0] < 192 * 1024**2:
            raise StudioError("请将集群 MySQL 的 max_allowed_packet 设为 256M，重新连接后再检查。")
    bus = Streams(cfg, scope)
    try:
        bus.client.ping()
        print(
            f"集群 {cfg.queue.cluster} 节点 {cfg.queue.node} 已连接 MySQL 与 Redis，在线 Worker {bus.live_workers()}",
            flush=True,
        )
    finally:
        bus.client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["init", "check"])
    cfg = Settings.load()
    try:
        if parser.parse_args().command == "init":
            initialize(cfg.queue)
        check(cfg)
    except (StudioError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    except RedisError:
        raise SystemExit("共享 Redis 不可用，请检查服务和连接配置。") from None


if __name__ == "__main__":
    main()
