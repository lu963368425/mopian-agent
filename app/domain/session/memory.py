"""跨对话记忆只保存受限的设计参数，不保存聊天、原图或商品卖点。"""

from collections.abc import Callable
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.domain.design.art import Palette
from app.domain.design.models import StudioError

Id = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Scope = Annotated[str, Field(pattern=r"^([a-f0-9]{32})?$")]
Reason = Literal[
    "like", "palette", "face", "anchor", "less_text", "less_props", "copy_like", "copy_dislike"
]


class Conflict(StudioError):
    pass


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class Rules(Record):
    palette: Palette | None = None
    anchor: Literal["left", "center", "right"] | None = None
    face: Literal["heavy", "brush", "display", "book"] | None = None
    strategy: Literal["studio", "graphic", "editorial"] | None = None
    copy_mode: Literal["title", "none"] | None = None
    series: Literal["unified", "varied"] | None = None
    props: Literal["minimal"] | None = None

    def values_set(self):
        return self.model_dump(exclude_none=True)


class Brand(Record):
    id: Id
    name: str = Field(min_length=1, max_length=32, pattern=r"^[^\x00-\x1F\x7F]+$")
    rules: Rules = Field(default_factory=Rules)


class ProfileSettings(Record):
    revision: int = Field(default=0, ge=0)
    enabled: bool = True
    personal: Rules = Field(default_factory=Rules)
    brands: list[Brand] = Field(default_factory=list, max_length=30)
    active: Scope = ""

    @model_validator(mode="after")
    def distinct(self):
        ids = {b.id for b in self.brands}
        if len(ids) != len(self.brands) or len({b.name.casefold() for b in self.brands}) != len(
            ids
        ):
            raise ValueError("品牌重复")
        if self.active and self.active not in ids:
            raise ValueError("品牌不存在")
        return self

    def current(self):
        return next((b.rules for b in self.brands if b.id == self.active), self.personal)


class Vote(Record):
    revision: int = Field(ge=0)
    scope: Scope
    job: Id
    reason: Reason | Literal["undo"]


class Example(Record):
    scope: Scope
    job: Id
    reason: Reason
    category: str
    subject_key: str = ""
    voice: str = Field(default="", max_length=16)
    ratio: float = Field(gt=0)
    quality: float = Field(ge=0, le=1)
    rules: Rules


class Memory(ProfileSettings):
    feedback: list[Example] = Field(default_factory=list)


class MemoryStore(Protocol):
    """按用户隔离的设计记忆。change 在同一事务内检查版本并保存或删除。"""

    storage_errors: tuple[type[Exception], ...]

    def read(self, owner: str) -> Memory: ...
    def change(
        self, owner: str, revision: int, edit: Callable[[Memory], Memory] | None
    ) -> Memory: ...
