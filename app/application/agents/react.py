"""Per-role AgentScope loops. Only the broker can bind a business action to an order."""

import asyncio
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from threading import Lock

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ReActConfig
from agentscope.credential import CredentialBase
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit
from pydantic import BaseModel, ConfigDict

from app.application.prompts.registry import prompt
from app.domain.design.models import StudioError


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Args(Empty):
    shot: str = ""
    variant: str = "auto"


PROBES = {
    "product": ("measure_source", "读取原片尺寸和清晰度指标"),
    "retrieval": ("measure_coverage", "查看同类商品召回覆盖"),
    "marketing": ("compare_evidence", "检查文案依据与已指定偏好"),
    "visual": ("read_composition", "查看优先画面、构图策略和返工目标"),
    "quality": ("measure_legibility", "核对阅读与构图质量指标"),
}
VARIANTS = {
    "inspect_product": ("detailed",),
    "search_designs": ("wide",),
    "selling_copy": ("产品说明", "日常对话", "设计叙事"),
    "evaluate_layout": ("strict",),
}


def tool(fn, name, description, schema=Empty):
    return FunctionTool(
        fn,
        name=name,
        description=description,
        input_schema=schema,
        is_concurrency_safe=False,
        permission=PermissionDecision(behavior=PermissionBehavior.ALLOW, message="仅本轮授权范围"),
    )


def block(name, data, index):
    return ToolCallBlock(id=f"op_{index}", name=name, input=json.dumps(data, ensure_ascii=False))


def sync(coro):
    """Bridge sync renderers and AgentScope callbacks already running on an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mopian-react") as pool:
        return pool.submit(copy_context().run, asyncio.run, coro).result()


@dataclass
class Order:
    goal: Callable
    act: Callable
    decide: Callable
    probe: Callable | None = None
    error: Exception | None = None
    pending: tuple | None = None
    observation: dict | None = None
    count: int = 0
    rounds: int = 0
    finished: bool = False
    entered: bool = False

    def choices(self, goal):
        for name, shot in goal.ready:
            yield name, shot, "auto"
            if self.observation is not None and not self.observation.get("locked"):
                for v in VARIANTS.get(name, ()):
                    yield name, shot, v


class RoleModel(ChatModelBase):
    """Bounded policy adapter. Remote decisions can only select an actual ready action."""

    def __init__(self, agent):
        super().__init__(
            credential=CredentialBase(),
            model="mopian-" + agent.role,
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
        )
        self.formatter = OpenAIChatFormatter()
        self.worker = agent
        self.order = None

    async def _call_api(self, model_name, messages, tools=None, **kwargs):
        order = self.order
        if order.error:
            return ChatResponse(content=[TextBlock(text="委派中断")], is_last=True)
        if order.pending is not None:
            raise StudioError("角色工具未执行，不允许重复请求。")
        agent = self.worker
        goal = order.goal()
        if not goal:
            order.finished = True
            return ChatResponse(content=[TextBlock(text="已交回主管")], is_last=True)
        choice = agent.decide(goal)
        if choice.task not in goal.ready:
            raise StudioError("角色提出了未授权的操作。")
        name, shot = choice.task
        variant = "auto"
        policy = "local"
        order.rounds += 1
        if order.probe and name in (*VARIANTS, "compose_candidates") and order.observation is None:
            name, shot = PROBES[agent.role][0], ""
            data = {}
        else:
            choices = list(order.choices(goal))
            if order.observation is not None:
                facts = order.observation
                if name == "inspect_product" and facts.get("small"):
                    variant = "detailed"
                if name == "search_designs" and facts.get("thin") and not facts.get("locked"):
                    variant = "wide"
                decision, policy = order.decide(agent, goal, choices, facts)
                if decision:
                    name, shot, variant = decision
            if (name, shot, variant) not in choices:
                raise StudioError("角色参数超出允许范围。")
            data = {"shot": str(shot), "variant": variant}
        order.pending = (name, shot, variant, policy)
        return ChatResponse(content=[block(name, data, order.rounds)], is_last=True)

    def bind_tool(self, name, description="", *, probe=False):
        def execute(**kwargs):
            order = self.order
            try:
                args = Args.model_validate(kwargs)
                if not order.pending or order.pending[:3] != (name, args.shot, args.variant):
                    raise StudioError("工具请求与本次决策不一致。")
                _, shot, variant, policy = order.pending
                order.pending = None
                goal = order.goal()
                if probe:
                    if not order.probe or order.observation is not None:
                        raise StudioError("重复或未授权的取证。")
                    order.observation = order.probe(goal)
                    return order.observation
                if (name, shot, variant) not in set(order.choices(goal)):
                    raise StudioError("角色的工具授权已过期。")
                evidence = PROBES[self.worker.role][0] if order.observation is not None else ""
                order.observation = None
                event = order.act((name, shot), variant, policy, evidence)
                order.count += 1
                return {"status": event.status, "count": event.count, "shot": event.shot}
            except Exception as exc:  # noqa: BLE001 - re-raised outside SDK tool conversion
                order.error = exc
                return "委派中断"

        return tool(
            execute, name, description or self.worker.label + " · " + name, Empty if probe else Args
        )


class RoleAgent(Agent):
    """Each role has its own toolkit, state, formatter, prompt and ReAct loop."""

    def __init__(self):
        self.prompt_key = "role_" + self.role
        model = RoleModel(self)
        tools = [model.bind_tool(name) for name in self.tools]
        tools.append(model.bind_tool(*PROBES[self.role], probe=True))
        super().__init__(
            name="mopian_" + self.role,
            system_prompt=prompt(self.prompt_key),
            model=model,
            toolkit=Toolkit(tools=tools),
            context_config=ContextConfig(compression_tool_enabled=False),
            injection_config=InjectionConfig(inject_runtime_state=False),
            react_config=ReActConfig(max_iters=32),
        )
        self.history = ()
        self.lock = Lock()

    async def solve(self, order):
        if order.entered or self.model.order is not None:
            raise StudioError("重复委派。")
        order.entered = True
        # Rebuild only from this role's last eight verified receipts, including on resume.
        self.state.context.clear()
        self.model.order = order
        try:
            await self.reply(UserMsg(name="supervisor", content=self.brief(order.goal())))
            if order.error:
                raise order.error
            if not order.finished or not order.count or order.pending:
                raise StudioError("角色未交回完整的工具结果。")
            return {"completed": order.count}
        finally:
            self.model.order = None

    def brief(self, goal, facts=None):
        return json.dumps(
            {
                "可用动作": goal.ready,
                "首选画面": goal.lead,
                "待重排": goal.fixes,
                "观察": facts or {},
                "本角色记录": [
                    [h.tool, h.shot, h.status, h.count, h.variant] for h in self.history
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )


class SubAgentTool(FunctionTool):
    def __init__(self, agent):
        self.agent = agent
        self.order = None

        async def delegate():
            try:
                return await agent.solve(self.order)
            except Exception as exc:  # noqa: BLE001 - re-raised outside SDK tool conversion
                self.order.error = exc
                return "委派中断"

        super().__init__(
            delegate,
            name="delegate_" + agent.role,
            description=agent.label,
            input_schema=Empty,
            is_concurrency_safe=False,
        )

    def propose(self, mission):
        if not mission.ready or any(t[0] not in self.agent.tools for t in mission.ready):
            raise StudioError("超出子 Agent 的工具权限。")
        return self.agent.decide(mission)

    def run(self, toolkit, order):
        async def invoke():
            self.order = order
            try:
                async for _ in toolkit.call_tool(block(self.name, {}, 0), AgentState()):
                    pass
                if order.error:
                    raise order.error
                if not order.entered or not order.finished or not order.count:
                    raise StudioError("子 Agent 未执行。")
            finally:
                self.order = None

        with self.agent.lock:
            sync(invoke())
