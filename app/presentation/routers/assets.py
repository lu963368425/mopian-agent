from fastapi import APIRouter
from fastapi.responses import FileResponse, Response

from app.domain.design.models import Style

from ..dependencies import StudioDep

router = APIRouter()


@router.get("/api/styles/{style}")
def preview(studio: StudioDep, style: Style):
    return Response(studio.style_preview(style), media_type="image/jpeg")


@router.get("/api/sample")
def sample(studio: StudioDep):
    return FileResponse(studio.sample_image)
