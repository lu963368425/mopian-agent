from fastapi import APIRouter

from ..dependencies import StudioDep
from ..schemas import Options, PublicCatalog

router = APIRouter()


@router.get("/api/queue")
def queue_status(studio: StudioDep):
    return studio.tasks.stats() if studio.tasks else {"backend": "local"}


@router.get("/api/models")
@router.get("/api/config", include_in_schema=False)
def models(studio: StudioDep) -> PublicCatalog:
    return PublicCatalog.model_validate(studio.registry.view())


@router.get("/api/model-options")
def model_options(studio: StudioDep) -> Options:
    return Options.model_validate(studio.registry.options())
