from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.application.usecases.submission import submit_job
from app.domain.design.models import Brief, Copy, Kind, StudioError, Style

from ..dependencies import StudioDep, route_for
from ..resources import asset
from ..uploads import photos

router = APIRouter()


@router.post("/api/jobs", status_code=202)
async def create(
    studio: StudioDep,
    routing: Annotated[
        tuple,
        Depends(
            route_for(
                "image",
                "master",
                "name",
                "selling_points",
                "style",
                "loose",
                "detail",
                "side",
                "back",
                "view_job",
            )
        ),
    ],
    image: Annotated[UploadFile | None, File()] = None,
    master: Annotated[UploadFile | None, File()] = None,
    loose: Annotated[UploadFile | None, File()] = None,
    detail: Annotated[UploadFile | None, File()] = None,
    side: Annotated[UploadFile | None, File()] = None,
    back: Annotated[UploadFile | None, File()] = None,
    view_job: Annotated[str, Form(pattern=r"^([0-9a-f]{32})?$")] = "",
    name: Annotated[str, Form()] = "",
    selling_points: Annotated[str, Form()] = "",
    style: Annotated[str, Form()] = "",
):
    if not image and not view_job:
        raise StudioError("请上传商品底图。")
    route, search = routing
    try:
        brief = Brief(
            name=name,
            selling_points=selling_points,
            style=style or Style.GARDEN,
            mode=route.mode,
            auto_style=not style,
            search=search
            and (
                route.settings.shopping or bool(route.search_mode and route.settings.vector_search)
            ),
        )
    except ValidationError:
        raise StudioError("请检查风格选项，商品名限 24 字，卖点限 100 字。") from None
    load = partial(photos, studio, image, loose, detail, side, back, view_job, master=master)
    job_id = await submit_job(studio, route, brief, load, run_in_threadpool)
    return {"id": job_id}


@router.get("/api/jobs")
def history(studio: StudioDep):
    return studio.store.recent()


@router.get("/api/jobs/{job_id}")
def get_job(studio: StudioDep, job_id: str):
    return studio.works.get(job_id)


@router.get("/api/jobs/{job_id}/files/{file}")
def view(studio: StudioDep, job_id: str, file: str):
    plan = studio.works.get(job_id, True)["plan"]
    files = {"cutout.png"} | {f"{kind}{suffix}.jpg" for kind in Kind for suffix in ("", "-small")}
    if plan.references:
        files.update(f"reference-{i}.jpg" for i in range(len(plan.references.samples)))
    if file not in files:
        raise HTTPException(404, "找不到图片。")
    return asset(studio, "jobs", job_id, file)


@router.get("/api/jobs/{job_id}/takes/{index}")
def take_preview(studio: StudioDep, job_id: str, index: int):
    data = studio.works.take(job_id, index)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@router.patch("/api/jobs/{job_id}/shots/{kind}")
def edit(studio: StudioDep, job_id: str, kind: Kind, text: Copy):
    return studio.works.edit(job_id, kind, text)


@router.get("/api/jobs/{job_id}/download")
def archive(studio: StudioDep, job_id: str):
    return Response(
        studio.works.archive(job_id),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="studio-{job_id[:8]}.zip"'},
    )
