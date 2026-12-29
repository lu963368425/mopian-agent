"""请求隔离。对话、直接生成及跨线程渲染共享同一运行边界。"""

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

from opentelemetry import context
from opentelemetry.trace import get_current_span

from app.domain.design.models import StudioError
from app.domain.execution import ContextUsage, Limits, RunAudit

from .budget import Budget
from .trace import stage, trace_id, tracer

MAX_STEPS = 8
active = ContextVar("mopian_run", default=None)
resume = ContextVar("mopian_resume", default=None)
logger = logging.getLogger(__name__)


class Harness:
    def __init__(self, settings):
        self.budget = Budget(getattr(settings, "limits", Limits()))
        from app.application.agents.supervisor import Supervisor

        self.supervisor = Supervisor(self)
        self.flash_wait_ms = 0
        self.tools = []
        self.contexts = []
        self.prompts = {}
        self._seen = set()
        self.guards = []
        self.planning = []
        self.context = context.get_current()
        self.tracer = tracer.get()
        self.trace_id = trace_id()
        self.checkpoints = resume.get()

    def snapshot(self):
        budget = self.budget
        with budget._lock:
            return {
                "agents": {k: v.model_dump() for k, v in budget.agents.items()},
                "delegations": [e.model_dump() for e in self.supervisor.events],
                "tools": self.tools,
                "contexts": [m.model_dump() for m in self.contexts],
                "prompts": self.prompts,
                "seen": self._seen,
                "guards": self.guards,
                "planning": self.planning,
                "remaining": max(0, budget.deadline - time.monotonic()),
                "usage": {
                    key: getattr(budget, key)
                    for key in (
                        "requests",
                        "images",
                        "tokens",
                        "estimated",
                        "failures",
                        "calls",
                        "blocked",
                        "streaks",
                    )
                },
            }

    def restore(self, state):
        self.contexts = [ContextUsage.model_validate(m) for m in state.get("contexts", [])]
        self.planning = state.get("planning", [])
        self.tools, self.prompts, self._seen, self.guards = (
            state[k] for k in ("tools", "prompts", "seen", "guards")
        )
        budget = self.budget
        with budget._lock:
            self.supervisor.restore(state)
            budget.deadline = min(budget.deadline, time.monotonic() + state["remaining"])
            for name in (
                "requests",
                "images",
                "tokens",
                "estimated",
                "failures",
                "calls",
                "blocked",
                "streaks",
            ):
                setattr(budget, name, state["usage"][name])

    @contextmanager
    def bind(self):
        token = active.set(self)
        restore = self.tracer and trace_id() != self.trace_id
        if restore:
            binding = tracer.set(self.tracer)
            parent = context.attach(self.context)
        try:
            yield self
        finally:
            if restore:
                context.detach(parent)
                tracer.reset(binding)
            active.reset(token)

    def record(self, code, detail, nodes=()):
        """Record bounded public outcomes. Do not store user input or provider content."""
        entry = {"code": code, "detail": detail, "nodes": list(nodes)}
        if len(self.planning) < 32 and (not self.planning or self.planning[-1] != entry):
            self.planning.append(entry)
            with stage("agent.plan", decision=code, nodes=len(nodes)):
                pass

    def note(self, code, *, denied=False):
        self.guards.append(code)
        with stage("harness." + code) as span:
            span.set_attribute("langfuse.observation.level", "ERROR" if denied else "WARNING")

    def reject(self, code, message):
        self.note(code, denied=True)
        raise StudioError(message)

    def enter(self, name, data, *, sources=()):
        self.budget.check_time()
        if len(self.tools) >= MAX_STEPS:
            self.reject("step_limit", "本轮工具调用已达上限。")
        if any(
            t in ("create_product_set", "revise_product_set", "show_product_image")
            for t in self.tools
        ):
            self.reject("terminal", "本轮作品操作已经结束。")
        # 每次新检索可再次分析，未发生新检索时禁止重复处理同一批候选。
        generation = (
            sum(t.startswith("search_") for t in self.tools) if name == "analyze_references" else 0
        )
        # auto 可能先查平台、再回退品牌目录。用实际目标识别进展。
        if name == "search_products":
            targets = sources if data.source == "auto" else [data.source]
            targets = tuple(sorted(s for s in targets if s != "brand")) or ("brand",)
            key = (name, targets, data.name)
        else:
            key = (name, data.model_dump_json(), generation)
        if key in self._seen:
            self.reject("loop", "本轮已执行过相同的工具请求，已停止重复调用。")
        self._seen.add(key)
        self.tools.append(name)

    def audit(self):
        return RunAudit(
            contexts=list(self.contexts),
            delegations=list(self.supervisor.events),
            tools=list(self.tools),
            prompts=dict(self.prompts),
            trace_id=self.trace_id,
            guards=list(self.guards),
            planning=list(self.planning),
            **self.budget.report(),
        )


@contextmanager
def execution(settings):
    if existing := active.get():
        yield existing
        return
    with Harness(settings).bind() as current:
        try:
            yield current
        finally:
            audit = current.audit()
            if tracer.get():
                span = get_current_span()
                for key in (
                    "requests",
                    "images",
                    "confirmed_tokens",
                    "estimated",
                    "failures",
                    "unpriced",
                    "cost_cny",
                ):
                    value = getattr(audit, key)
                    if value is not None:
                        span.set_attribute("mopian." + key, value)
                for key, version in audit.prompts.items():
                    span.set_attribute("mopian.prompt." + key, version)
                if audit.blocked:
                    span.set_attribute("mopian.blocked", audit.blocked)
            logger.info("单轮执行摘要 %s", audit.model_dump_json())


def workflow_scope(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with (
            stage("workflow." + method.__name__),
            execution(getattr(self.agent.provider, "cfg", None)),
        ):
            return method(self, *args, **kwargs)

    return wrapped


def recovery(code):
    if current := active.get():
        current.note(code)
