"""兼容升级前 Worker 通过 multiprocessing 传递的 TraceConfig。"""

from .observability.tracing import TraceConfig

__all__ = ["TraceConfig"]
