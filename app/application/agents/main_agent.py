"""每轮一个 AgentScope 主 Agent。每步仅向模型提供可用工具和结构化的业务观察。"""

import uuid

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ReActConfig
from agentscope.credential import CredentialBase
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatModelBase, ChatResponse

from app.application.agents.orchestrator import Orchestrator
from app.application.harness import MAX_STEPS, execution
from app.application.harness.trace import stage
from app.application.prompts.registry import prompt
from app.application.tools.product_tools import ProductTools
from app.application.workflows.resume import restore_turn, save_turn
from app.domain.design.models import StudioError
from app.domain.session.chat import Direction


def response(block):
    return ChatResponse(content=[block], is_last=True)


class StudioChatModel(ChatModelBase):
    def __init__(self, turn, registry):
        super().__init__(
            credential=CredentialBase(),
            model="mopian",
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
        )
        self.formatter = OpenAIChatFormatter()
        self.turn = turn
        self.registry = registry
        self.steps = 0
        self.pending = False
        self.director = Orchestrator(turn, registry)
        self.saved_choice = restore_turn(registry, self.director)
        self.steps = len(turn.observations)

    async def _call_api(self, model_name, messages, tools=None, tool_choice=None, **kwargs):
        t = self.turn
        if self.registry.failed or t.final is not None:
            return response(TextBlock(text="本轮结束。"))
        if self.pending and len(t.observations) != self.steps:
            raise StudioError("工具未正常返回，已停止本轮操作。")
        if self.steps >= MAX_STEPS:
            raise StudioError("本轮工具调用已达上限。")
        with stage("agent.decide", step=self.steps + 1):
            if cp := self.registry.harness.checkpoints:
                cp.phase = f"decide/{self.steps}"
            choice = self.saved_choice or self.director.decide(tools, self.steps)
        if isinstance(choice, Direction):
            t.final = choice
            return response(TextBlock(text=choice.answer))
        name, args = choice
        data = self.registry.validate(name, args)
        if cp and not self.saved_choice:
            save_turn(self.registry, "下一步工具决策", choice)
        self.saved_choice = None
        self.steps += 1
        self.pending = True
        return response(
            ToolCallBlock(
                id=uuid.uuid4().hex, name=name, input=data.model_dump_json(exclude_defaults=True)
            )
        )


async def run_agent(turn):
    with stage("mopian.agent", "agent"), execution(turn.cfg) as run:
        try:
            command = turn.studio.memory.command(turn)
            if command is not None:
                return command
            return await _reply(turn)
        finally:
            turn.trace.execution = run.audit()


async def _reply(turn):
    registry = ProductTools(turn)
    model = StudioChatModel(turn, registry)
    agent = Agent(
        name="mopian",
        system_prompt=prompt("agent"),
        model=model,
        toolkit=registry.toolkit,
        context_config=ContextConfig(compression_tool_enabled=False),
        injection_config=InjectionConfig(inject_runtime_state=False),
        react_config=ReActConfig(max_iters=MAX_STEPS + 2),
    )
    await agent.reply(UserMsg(name="user", content=turn.text or "为底图生成商品套图"))
    if registry.failed:
        raise registry.failed
    if turn.final is None:
        raise StudioError("主 Agent 未完成本轮操作，请重试。")
    return turn.final
