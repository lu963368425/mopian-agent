"""所有模型共用一份并发安全的单轮账本。不持有请求、模型响应或密钥。"""

import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from threading import Lock

from app.domain.design.models import StudioError
from app.domain.execution import AgentUsage, Limits

_actor = ContextVar("studio_actor", default=None)


class BudgetExceeded(StudioError):
    category = "budget"


def estimate(value):
    # 只度量消息、工具 schema 及每张缩略图，不把 base64 当成自然语言。
    if isinstance(value, list):
        return sum(map(estimate, value))
    if isinstance(value, dict):
        if value.get("type") == "image_url":
            return 1024
        return 4 + sum(len(k) + estimate(v) for k, v in value.items())
    if isinstance(value, str):
        return (len(value.encode()) + 1) // 2
    return len(json.dumps(value))


class Budget:
    def __init__(self, limits: Limits):
        self.limits = limits
        self._lock = Lock()
        self.requests = self.images = self.tokens = self.estimated = self.failures = 0
        self.blocked = []
        self.deadline = time.monotonic() + limits.seconds
        self.streaks = {}
        self.calls = []
        self._decisions = set()
        self.agents: dict[str, AgentUsage] = {}

    @property
    def actor(self):
        binding = _actor.get()
        return binding[1] if binding and binding[0] is self else "supervisor"

    @contextmanager
    def delegate(self, role, *, planning=False):
        self.check_time()
        with self._lock:
            if self.actor != "supervisor" or role not in self.agents:
                self._deny("角色委派")
            meter = self.agents[role]
            if meter.steps >= meter.limits.steps:
                self._deny(role + " 工具步数")
            if not planning:
                meter.steps += 1
        token = _actor.set((self, role))
        try:
            yield
        finally:
            _actor.reset(token)

    def claim_decision(self, role, limit):
        """Count failed attempts too. Completed calls may come from a restored checkpoint."""
        with self._lock:
            self._decisions.update(c.agent for c in self.calls if c.operation == "agent_decision")
            if role in self._decisions or len(self._decisions) >= min(5, limit):
                return False
            self._decisions.add(role)
            return True

    def _role_limit(self, count):
        meter = self.agents.get(self.actor)
        if meter:
            if meter.requests >= meter.limits.requests:
                return self.actor + " 模型请求"
            if meter.images + count > meter.limits.images:
                return self.actor + " 生图"
        return None

    def _deny(self, reason):
        if reason not in self.blocked:
            self.blocked.append(reason)
        if reason == "同模型连续失败":
            raise BudgetExceeded("同模型连续失败，本轮已停止调用该模型。")
        if reason == "执行时长":
            raise BudgetExceeded("本轮执行时长已达上限，已停止后续操作。")
        raise BudgetExceeded(f"本轮{reason}预算不足，已阻止这次模型请求。")

    def available_tokens(self):
        with self._lock:
            return max(0, self.limits.tokens - self.tokens)

    def can_request_image(self):
        """规划阶段只记录实际阻止的原因。真正发出请求仍由 reserve 原子扣减。"""
        with self._lock:
            if self.requests >= self.limits.requests:
                reason = "模型请求"
            elif self.images >= self.limits.images:
                reason = "生图"
            else:
                reason = self._role_limit(1)
                if not reason:
                    return True
            if reason not in self.blocked:
                self.blocked.append(reason)
            return False

    def check_time(self):
        if time.monotonic() >= self.deadline:
            with self._lock:
                self._deny("执行时长")

    @contextmanager
    def reserve(self, payload, *, service=None):
        # 图片生成按张数和请求次数计。对话及视觉按估计输入 + 输出上限预留。
        image = "messages" not in payload
        count = payload.get("n", payload.get("parameters", {}).get("n", 1)) if image else 0
        if image and (type(count) is not int or count < 1):
            raise StudioError("生图请求张数无效。")
        inputs = 0 if image else estimate(payload)
        self.check_time()
        with self._lock:
            if service and self.streaks.get(service, 0) >= self.limits.failure_limit:
                self._deny("同模型连续失败")
            if self.requests >= self.limits.requests:
                self._deny("模型请求")
            if self.images + count > self.limits.images:
                self._deny("生图")
            if reason := self._role_limit(count):
                self._deny(reason)
            meter = self.agents.get(self.actor)
            reserved = 0
            if not image:
                available = self.limits.tokens - self.tokens - inputs
                if meter:
                    allowance = meter.limits.tokens - meter.tokens - inputs
                    if allowance < 128:
                        self._deny(self.actor + " 文本与视觉 Token")
                    available = min(available, allowance)
                output = min(payload.get("max_tokens", 2048), available)
                if output < 128:
                    self._deny("文本与视觉 Token")
                payload["max_tokens"] = output
                reserved = inputs + output
            self.requests += 1
            self.images += count
            self.tokens += reserved
            self.estimated += reserved
            if meter:
                meter.requests += 1
                meter.images += count
                meter.tokens += reserved
        usage = {}
        try:
            yield usage
        except BaseException:
            # 请求已尝试，网络超时也不能假定未扣费。
            with self._lock:
                self.failures += 1
                if meter:
                    meter.failures += 1
                if service:
                    self.streaks[service] = self.streaks.get(service, 0) + 1
            raise
        else:
            actual = usage.get("total_tokens")
            with self._lock:
                if service:
                    self.streaks.pop(service, None)
                if not image and type(actual) is int and 0 < actual < 2**53:
                    self.tokens += actual - reserved
                    self.estimated -= reserved
                    if meter:
                        meter.tokens += actual - reserved

    def record(self, call):
        with self._lock:
            self.calls.append(call.model_copy(update={"agent": self.actor}))

    def report(self):
        with self._lock:
            known = [Decimal(c.cost_cny) for c in self.calls if c.cost_cny is not None]
            return {
                "agents": {k: v.model_copy() for k, v in self.agents.items()},
                "calls": list(self.calls),
                "cost_cny": format(sum(known), "f") if known else None,
                "confirmed_tokens": sum(c.total_tokens or 0 for c in self.calls),
                "unpriced": self.requests - len(known),
                "limits": self.limits,
                "requests": self.requests,
                "images": self.images,
                "tokens": self.tokens,
                "estimated": self.estimated,
                "failures": self.failures,
                "blocked": list(self.blocked),
            }
