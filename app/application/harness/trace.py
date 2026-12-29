"""只跟踪本服务显式创建的 span，不读取客户端传入的上下文或记录异常正文。"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import StatusCode

from app.domain.design.models import ModelHTTPError, StudioError

tracer = ContextVar("mopian_tracer", default=None)
noop = trace.NoOpTracer()


def trace_id():
    ctx = trace.get_current_span().get_span_context()
    return f"{ctx.trace_id:032x}" if ctx.is_valid and tracer.get() else ""


def error_kind(exc):
    if isinstance(exc, ModelHTTPError):
        return "model_http"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "connection"
    if isinstance(exc, StudioError):
        return getattr(exc, "category", "studio")
    if isinstance(exc, OSError):
        return "io"
    return "internal"


def mark_error(span, code, status=None):
    span.set_status(StatusCode.ERROR, code)
    span.set_attribute("error.type", code)
    span.set_attribute("langfuse.observation.level", "ERROR")
    span.set_attribute("langfuse.observation.status_message", code)
    if type(status) is int:
        span.set_attribute("http.response.status_code", status)


def handled(exc):
    if tracer.get():
        mark_error(trace.get_current_span(), error_kind(exc), getattr(exc, "status", None))


@contextmanager
def stage(name, kind="span", *, root=False, **attributes):
    # 无自动异常事件，避免异常正文、用户文本及带凭据的 URL 被 SDK 记录。
    with (tracer.get() or noop).start_as_current_span(
        name,
        context=Context() if root else None,
        record_exception=False,
        set_status_on_exception=False,
        attributes={
            "langfuse.observation.type": kind,
            **{"mopian." + k: v for k, v in attributes.items()},
        },
    ) as span:
        try:
            yield span
        except BaseException as exc:
            if span.is_recording() and span.status.status_code != StatusCode.ERROR:
                mark_error(span, error_kind(exc), getattr(exc, "status", None))
            raise


def measured(name, kind="span"):
    def wrap(method):
        @wraps(method)
        def call(*args, **kwargs):
            with stage(name, kind):
                return method(*args, **kwargs)

        return call

    return wrap
