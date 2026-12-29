from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.composition import Studio
from app.infrastructure.config import ROOT, Settings
from app.infrastructure.observability.tracing import Telemetry

from .middleware import install_middleware
from .routers import assets, jobs, memory, runs, system, threads


def create_app(settings: Settings | None = None, **adapters):
    cfg = settings or Settings.load()

    @asynccontextmanager
    async def lifespan(app):
        studio = Studio(cfg, **adapters)
        app.state.studio = studio
        app.state.settings = cfg
        app.state.telemetry = Telemetry(cfg)
        try:
            await run_in_threadpool(studio.prepare_demo)
            yield
        finally:
            if studio.tasks:
                studio.tasks.bus.client.close()
            else:
                studio.chat_pool.shutdown(wait=True)
                studio.pool.shutdown(wait=True)
            await run_in_threadpool(app.state.telemetry.close)

    api = FastAPI(title="墨片 Agent", version="0.1.0", lifespan=lifespan)
    install_middleware(api)
    api.include_router(system.router)
    api.include_router(memory.router)
    api.include_router(threads.router)
    api.include_router(runs.router)
    api.include_router(assets.router)
    api.include_router(jobs.router)

    dist = ROOT / "frontend/dist"
    if dist.is_dir():
        api.mount("/", StaticFiles(directory=dist, html=True), name="studio")
    return api


app = create_app()
