"""单轮资源限制及可公开的运行记录。"""

from pydantic import BaseModel, ConfigDict, Field


class Limits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    requests: int = Field(default=16, ge=0, le=100)
    images: int = Field(default=2, ge=0, le=8)
    tokens: int = Field(default=64000, ge=0, le=2_000_000)
    seconds: int = Field(default=900, ge=1, le=86400)
    failure_limit: int = Field(default=3, ge=1, le=100)


class AgentQuota(BaseModel):
    """角色上限与全局上限同时生效。"""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    steps: int = Field(ge=0, le=32)
    requests: int = Field(ge=0, le=100)
    images: int = Field(default=0, ge=0, le=8)
    tokens: int = Field(ge=0, le=2_000_000)


class AgentUsage(BaseModel):
    limits: AgentQuota
    steps: int = Field(default=0, ge=0)
    requests: int = Field(default=0, ge=0)
    images: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)


class Delegation(BaseModel):
    """只记结构化执行结果，不把对话、素材或模型输出写入角色履历。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    agent: str
    tool: str
    shot: str = ""
    status: str = Field(pattern="^(done|empty|repair|failed)$")
    count: int = Field(default=0, ge=0)
    policy: str = Field(default="legacy", pattern="^(legacy|local|model|fallback)$")
    variant: str = Field(default="", max_length=20)
    probe: str = Field(default="", max_length=32)
    turn: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(ge=0)


class ModelCall(BaseModel):
    """公开的单次调用摘要，只使用业务角色，不含后端连接标识。"""

    operation: str
    agent: str = "supervisor"
    elapsed_ms: int
    gate_ms: int = Field(default=0, ge=0)
    error: str = ""
    http_status: int | None = None
    business_code: str = Field(default="", pattern=r"^(?:[0-9]{4})?$")
    retry_after_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    images: int = 0
    cost_cny: str | None = None
    rate: str = ""


class ContextUsage(BaseModel):
    """仅记录估算用量和来源计数。"""

    turns: int
    compacted: bool
    ceiling: int
    fixed: int
    history: int
    previous: int
    output: int
    protected: int
    recalled: int
    engine: str
    media: bool


class RunAudit(BaseModel):
    contexts: list[ContextUsage] = Field(default_factory=list)
    limits: Limits
    tools: list[str]
    prompts: dict[str, str]
    requests: int
    images: int
    tokens: int
    estimated: int
    failures: int
    blocked: list[str]
    trace_id: str = ""
    calls: list[ModelCall] = Field(default_factory=list)
    confirmed_tokens: int = 0
    cost_cny: str | None = None
    unpriced: int = 0
    planning: list[dict] = Field(default_factory=list)
    guards: list[str] = Field(default_factory=list)
    agents: dict[str, AgentUsage] = Field(default_factory=dict)
    delegations: list[Delegation] = Field(default_factory=list)


class SharedUnavailable(OSError):
    """对外只给出固定报错，避免泄漏数据库地址或请求内容。"""
