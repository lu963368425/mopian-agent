"""在主 Agent 入口处理用户明确的记忆指令，在底图识别后再召回案例。"""

import logging
import re

from app.domain.design.models import StudioError
from app.domain.session.chat import Direction
from app.domain.session.memory import Conflict, Memory, MemoryStore, Rules

from ..harness.trace import stage
from .selector import LABELS, Recall, select, snapshot

logger = logging.getLogger(__name__)
COMMAND = re.compile(
    r"^(?:请|帮我)?记住(?:我的)?(?:设计)?(?:偏好)?[，,：: ]*(?:以后|今后|默认)?(?:我)?(?:都)?(?:用|喜欢|使用)?(.+?)[。！!]*$"
)
ALIASES = {
    "暖色": ("palette", "amber"),
    "暖色调": ("palette", "amber"),
    "暖调": ("palette", "amber"),
    "冷色调": ("palette", "cobalt"),
    "冷色": ("palette", "cobalt"),
    "冷调": ("palette", "cobalt"),
    "自然光影": ("palette", "jade"),
    "大标题": ("face", "heavy"),
    "粗体": ("face", "heavy"),
    "粗体标题": ("face", "heavy"),
    "标题加粗": ("face", "heavy"),
    "标题用粗体": ("face", "heavy"),
    "手写体": ("face", "brush"),
    "不要道具": ("props", "minimal"),
    "不要文字": ("copy_mode", "none"),
    "只留标题": ("copy_mode", "title"),
    "少文字": ("copy_mode", "title"),
    "少文案": ("copy_mode", "title"),
    **{v: (key, k) for key, choices in LABELS.items() for k, v in choices.items()},
}


def parse_command(text):
    match = COMMAND.fullmatch(text)
    if not match:
        return None
    result = {}
    for part in re.split(r"[、，,；;和\s]+", match[1]):
        part = re.sub(r"^(?:商品|主体)(?:放在|放|偏|靠)([左右])(?:侧|边)?$", r"主体靠\1", part)
        item = ALIASES.get(part.replace("商品", "主体"))
        if not item or item[0] in result:
            return None
        result[item[0]] = item[1]
    return Rules(**result)


class DesignMemory:
    def __init__(self, backend: MemoryStore, jobs):
        self.backend = backend
        self.jobs = jobs
        self.unavailable_errors = (OSError, ValueError, *backend.storage_errors)

    def read(self, owner):
        return self.backend.read(owner)

    def forget(self, owner, revision):
        return self.backend.change(owner, revision, None)

    def available(self, job):
        return self.jobs.has_scene(job)

    def save(self, owner, settings):
        def replace(previous):
            scopes = {b.id for b in settings.brands} | {""}
            return Memory(
                **settings.model_dump(),
                feedback=[v for v in previous.feedback if v.scope in scopes],
            )

        return self.backend.change(owner, settings.revision, replace)

    def vote(self, owner, vote):
        example = None
        if vote.reason != "undo":
            job = self.jobs.get(vote.job)
            if not job or job["state"] != "done" or not job["plan"] or not self.available(vote.job):
                raise StudioError("只能评价已完成且仍可查看的作品。")
            review = job["plan"].review
            if vote.reason == "like" and review and review.status == "manual":
                raise StudioError("这套图仍需人工复核，暂不能作为优秀案例。")
            example = snapshot(job["plan"], vote)
            if vote.reason in {"copy_like", "copy_dislike"} and not example.voice:
                raise StudioError("此作品没有可学习的自动卖点文案，或文案已被改写。")
            if vote.reason in {"face", "anchor", "palette"} and not getattr(
                example.rules, vote.reason
            ):
                raise StudioError("这套图缺少对应的设计信息，请选择其他反馈。")

        def update(memory):
            if vote.scope != memory.active or (not memory.enabled and example):
                raise Conflict("当前品牌或记忆开关已变化，请刷新后重试。")
            memory.feedback = [
                v for v in memory.feedback if (v.scope, v.job) != (vote.scope, vote.job)
            ]
            if example:
                if len(memory.feedback) >= 500:
                    raise StudioError("已记住 500 条反馈，请先移除不再需要的反馈。")
                memory.feedback.insert(0, example)
            return memory

        return self.backend.change(owner, vote.revision, update)

    def command(self, turn):
        if turn.image is not None or not turn.memory_owner or not COMMAND.fullmatch(turn.text):
            return None
        rules = parse_command(turn.text)
        if not rules:
            return Direction(
                answer="未保存。请单独发送能识别的设计选项，例如「记住，暖色调，主体靠右，大标题」，也可以打开「设计记忆」逐项选择。"
            )
        with stage("memory.remember"):
            try:
                profile = self.backend.read(turn.memory_owner)
                if not profile.enabled:
                    return Direction(answer="设计记忆已暂停，没有保存偏好。")
                target = profile.current()
                for key, value in rules.values_set().items():
                    setattr(target, key, value)
                self.backend.change(turn.memory_owner, profile.revision, lambda _: profile)
            except Conflict:
                return Direction(answer="记忆有更新，本次未保存，请重新发送。")
            except self.unavailable_errors:
                return Direction(answer="记忆暂时不可用，本次未保存。")
            name = "当前品牌规范" if profile.active else "个人偏好"
            return Direction(
                answer=f"已记入{name}，包括{Recall(rules).labels()}。新对话上传底图也会沿用，可在「设计记忆」里修改。"
            )

    def recall(self, turn):
        if not turn.memory_owner or turn.read_only:
            return Recall()
        try:
            with stage("memory.recall") as span:
                result = select(
                    self.backend.read(turn.memory_owner),
                    turn.profile,
                    turn.subject,
                    turn.text,
                    turn.hint,
                    self.available,
                )
                span.set_attribute("mopian.memory.fields", len(result.rules.values_set()))
                span.set_attribute("mopian.memory.example", bool(result.example))
                return result
        except self.unavailable_errors as exc:
            logger.warning("设计记忆暂不可用 %s", type(exc).__name__)
            return Recall(unavailable=True)
