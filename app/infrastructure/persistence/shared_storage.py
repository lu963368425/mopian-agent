"""跨主机的共享任务库。文件与作品元数据在同一事务发布，节点临时目录不充当缓存。"""

import re
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.domain.design.models import StudioError
from app.infrastructure.persistence import cluster_db
from app.infrastructure.persistence.storage import JobStore
from app.infrastructure.queue.task_state import check_lease, in_attempt


def checked(name, digest, body):
    if (
        not re.fullmatch(r"[a-zA-Z0-9_.-]+\.(jpg|png|webp)", name)
        or sha256(body).hexdigest() != digest
    ):
        raise StudioError("共享图片校验失败，请检查共享库。")
    return body


def publish_files(db, scope, key, folder):
    db.execute("DELETE FROM studio_files WHERE scope=? AND task=?", (scope, key))
    for item in folder.iterdir():
        if (
            not item.is_file()
            or item.is_symlink()
            or item.name in ("input.png", "mask.png")
            or item.suffix not in (".jpg", ".png", ".webp")
        ):
            continue
        body = item.read_bytes()
        digest = sha256(body).hexdigest()
        db.execute(
            "INSERT INTO studio_files VALUES(?,?,?,?,?)", (scope, key, item.name, digest, body)
        )


class SharedStore(JobStore):
    shared = True

    def __init__(self, settings):
        self.config = settings.queue
        self.root = settings.data / "jobs"
        self.root.mkdir(exist_ok=True, parents=True)
        with self.session() as db:
            self.store_id = cluster_db.identity(db, self.config)

    def session(self):
        return cluster_db.session(self.config)

    def reap_stages(self):
        """崩溃节点重启后，只回收已确定失效的本机渲染目录。"""
        stages = []
        for folder in self.root.glob(".stage-*"):
            match = re.fullmatch(r"\.stage-([a-f0-9]{32})-([a-f0-9]{32})-.+", folder.name)
            if match and folder.is_dir() and not folder.is_symlink():
                stages.append(match.groups())
        if stages:
            with self.session() as db:
                live = set(db.execute("SELECT id,token FROM queue_tasks WHERE state='running'"))
            for key, token in stages:
                if (key, token) not in live:
                    self.discard_stage(key, token)

    @contextmanager
    def demo(self):
        # 两个 API 同时冷启时，只让一个进程创建示例，失败后可重新生成。
        with self.session() as db:
            if not db.execute("SELECT GET_LOCK(?,120)", ("demo-" + self.store_id,)).fetchone()[0]:
                raise StudioError("等待共享示例初始化超时。")
            yield

    def create(self, job_id):
        with self.session() as db:
            check_lease(db)
            db.execute(
                """INSERT INTO jobs(id,created,state,progress,message)
                         VALUES(?,?,'queued',0,'等待生成')
                         ON DUPLICATE KEY UPDATE id=id""",
                (job_id, int(db.now())),
            )

    def update(self, job_id, state, progress, message, plan=None):
        with self.session() as db:
            check_lease(db)
            if state == "done":
                folder = self.workdir(job_id)
                if folder == self.root / job_id or not (in_attempt() or job_id == "demo"):
                    raise StudioError("请使用隔离的任务目录发布成品。")
                publish_files(db, "jobs", job_id, folder)
                check_lease(db)
            db.execute(
                """UPDATE jobs SET state=?, progress=?,message=?,
                       plan=COALESCE(?,plan),version=version+1 WHERE id=?""",
                (state, progress, message, plan.model_dump_json() if plan else None, job_id),
            )

    def publish_edit(self, key, folder, plan, version):
        with self.session() as db:
            result = db.execute(
                """UPDATE jobs SET version=version+1,plan=?,message='文案已更新'
                              WHERE id=? AND state='done' AND version=?""",
                (plan.model_dump_json(), key, version),
            )
            if result.rowcount != 1:
                raise StudioError("其他页面已经更新作品，请刷新后再编辑。")
            publish_files(db, "jobs", key, folder)

    @contextmanager
    def published(self, job_id, version):
        # 一致性快照覆盖版本和全套文件，渲染期间不占用连接或数据库锁。
        with TemporaryDirectory(dir=self.root, prefix=".read-") as temp:
            with self.session() as db:
                if not db.execute(
                    "SELECT 1 FROM jobs WHERE id=? AND version=? AND state='done'",
                    (job_id, version),
                ).fetchone():
                    raise StudioError("作品版本已变化，请刷新后重试。")
                for name, digest, body in db.execute(
                    "SELECT name,digest,body FROM studio_files WHERE scope='jobs' AND task=?",
                    (job_id,),
                ):
                    (Path(temp) / name).write_bytes(checked(name, digest, body))
            yield Path(temp)

    def asset(self, scope, key, name):
        with self.session() as db:
            row = db.execute(
                "SELECT digest,body FROM studio_files WHERE scope=? AND task=? AND name=?",
                (scope, key, name),
            ).fetchone()
            return checked(name, *row) if row else None

    def has_scene(self, job):
        with self.session() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM studio_files WHERE scope='jobs' AND task=? AND name='scene.jpg'",
                    (job,),
                ).fetchone()
            )

    def save_report(self, key, copy):
        with TemporaryDirectory(dir=self.workdir(key)) as temp:
            folder = Path(temp)
            copy(folder)
            with self.session() as db:
                check_lease(db)
                publish_files(db, "reports", key, folder)
