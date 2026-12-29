import hashlib
import re
import secrets

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.application.harness.trace import mark_error, stage, trace_id
from app.application.usecases.submission import CapacityExceeded
from app.application.usecases.works import WorkConflict, WorkNotFound
from app.domain.design.models import MAX_BYTES, StudioError
from app.domain.execution import SharedUnavailable


def install_middleware(api: FastAPI):
    api.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
    )

    @api.middleware("http")
    async def local_only(request: Request, call_next):
        path = request.url.path
        if request.method in {"POST", "PATCH", "PUT"} and path.startswith("/api/"):
            route = path if path in {"/api/runs", "/api/chat", "/api/jobs"} else "/api/edit"
            with (
                request.app.state.telemetry.bind(),
                stage("http." + request.method + " " + route, root=True) as span,
            ):
                response = await handle(request, call_next)
                span.set_attribute("http.response.status_code", response.status_code)
                if response.status_code >= 400:
                    mark_error(span, "request_failed")
                response.headers["X-Trace-Id"] = trace_id()
                return response
        return await handle(request, call_next)

    async def handle(request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
                return JSONResponse({"detail": "仅接受本地页面发起的请求。"}, 403)
            length = request.headers.get("content-length", "")
            if (
                request.method == "DELETE"
                and not length
                and "transfer-encoding" not in request.headers
            ):
                length = "0"
            limit = (
                2 * MAX_BYTES
                if request.url.path in {"/api/chat", "/api/runs", "/api/jobs"}
                else MAX_BYTES
            )
            if not length.isdigit() or int(length) > limit + 65536:
                return JSONResponse({"detail": "请求过大，单张最多 16 MB，合计最多 32 MB。"}, 413)
        scoped = request.url.path in {
            "/api/chat",
            "/api/runs",
            "/api/memory",
            "/api/memory/feedback",
        }
        if scoped:
            token = request.cookies.get("mopian_memory", "")
            fresh = not re.fullmatch("[a-f0-9]{64}", token)
            if fresh:
                token = secrets.token_hex(32)
            request.state.memory_owner = hashlib.sha256(token.encode()).hexdigest()
        response = await call_next(request)
        if scoped and fresh:
            response.set_cookie(
                "mopian_memory",
                token,
                httponly=True,
                samesite="strict",
                path="/api",
                max_age=365 * 86400,
                secure=request.url.scheme == "https",
            )
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        # 框架默认错误可能包含来自旧客户端的完整请求值。
        return JSONResponse({"detail": "请检查提交的参数、消息长度和文件格式。"}, 422)

    @api.exception_handler(SharedUnavailable)
    async def unavailable(_, exc):
        return JSONResponse({"detail": "共享存储暂不可用，请稍后查看原任务状态。"}, status_code=503)

    @api.exception_handler(WorkNotFound)
    async def missing(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @api.exception_handler(WorkConflict)
    async def conflict(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @api.exception_handler(CapacityExceeded)
    async def full(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=429)

    @api.exception_handler(StudioError)
    async def fail(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)
