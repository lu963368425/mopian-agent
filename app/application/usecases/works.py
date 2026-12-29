"""作品读取、素材复用、文案编辑和导出。读取时绑定具体发布版本。"""

import io
import zipfile

from app.application.product.materials import archived_views
from app.application.product.takes import preview
from app.domain.design.models import Copy, Kind


class WorkNotFound(Exception):
    pass


class WorkConflict(Exception):
    pass


class Works:
    def __init__(self, store, workflow):
        self.store = store
        self.workflow = workflow

    def get(self, job_id: str, completed=False):
        row = self.store.get(job_id)
        if row is None:
            raise WorkNotFound("找不到这套作品。")
        if completed and row["state"] != "done":
            raise WorkConflict("套图尚未完成。")
        return row

    def restore(self, job_id, extras):
        row = self.get(job_id, completed=True)
        with self.store.published(job_id, row["version"]) as folder:
            return archived_views(row["plan"], folder, extras)

    def take(self, job_id: str, index: int):
        row = self.get(job_id, completed=True)
        plan = row["plan"]
        if not plan.production or not 0 <= index < len(plan.production.takes):
            raise WorkNotFound("找不到该实拍。")
        with self.store.published(job_id, row["version"]) as folder:
            return preview(folder, plan, index)

    def edit(self, job_id: str, kind: Kind, text: Copy):
        if job_id == "demo":
            raise WorkConflict("请先使用示例生成自己的套图。")
        with self.workflow.edit_lock:
            row = self.get(job_id, completed=True)
            with self.store.published(job_id, row["version"]) as folder:
                self.workflow.rewrite(
                    job_id, folder, row["plan"], kind, text, version=row["version"]
                )
            return self.get(job_id)

    def archive(self, job_id: str) -> bytes:
        with self.workflow.edit_lock:
            row = self.get(job_id, completed=True)
            plan = row["plan"]
            output = io.BytesIO()
            with (
                self.store.published(job_id, row["version"]) as folder,
                zipfile.ZipFile(output, "w") as z,
            ):
                for i, shot in enumerate(plan.shots, 1):
                    z.write(folder / f"{shot.kind}.jpg", f"{i:02}-{shot.label}.jpg")
                z.writestr("设计方案.json", plan.model_dump_json(indent=2))
        return output.getvalue()
