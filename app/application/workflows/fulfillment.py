"""作品创建、修订和交付。"""

import logging
import time
import uuid
from contextvars import copy_context

from app.application.agents.agent import SCENE_NAMES
from app.application.harness import active
from app.application.harness.trace import stage
from app.application.memory.selector import STYLES
from app.application.retrieval.research import adapt
from app.domain.design.models import Kind, StudioError, Style
from app.domain.session.chat import Direction

logger = logging.getLogger(__name__)


def render(turn, d, proposals=None):
    store = turn.studio.store
    folder = store.workdir(turn.job_id) if turn.queued else store.root / turn.job_id

    def step(percent, message):
        store.update(turn.job_id, "running", percent, message)
        turn.trace.progress(percent, message)

    if d.action == "revise":
        if turn.search_mode == "off" and d.style:
            turn.plan.references = None
            turn.plan.brief.search = False
        with store.published(turn.prior["id"], turn.prior["version"]) as original:
            turn.workflow.revise(
                turn.job_id,
                folder,
                original,
                turn.plan,
                d,
                turn.mode,
                turn.trace.progress,
            )
        row = store.get(turn.job_id)
        if row["state"] == "failed":
            raise StudioError(row["message"])
        return
    turn.subject.save(folder / "cutout.png", compress_level=3)
    plan = active.get().supervisor.perform(
        "draft_copy",
        turn.workflow.agent.compose,
        turn.brief(d),
        turn.profile,
        turn.idea,
        subject=turn.subject,
        proposals=proposals,
        request=turn.text,
    )
    if turn.study:
        plan.references = turn.study
        adapt(plan)
        turn.copy_references(folder)
    turn.workflow.render(
        turn.job_id, folder, plan, d, step, turn.image, turn.text, turn.extras, recall=turn.recall
    )


def commit(turn, name, data, result):
    action = {
        "create_product_set": "create",
        "revise_product_set": "revise",
        "show_product_image": "show",
    }[name]
    fields = data.model_dump()
    proposals = {k: fields.pop(f"ad_{k}", "") for k in (Kind.SCENE, Kind.FEATURE, Kind.DETAIL)}
    d = turn.merge(Direction(action=action, **fields))
    if action == "create":
        from app.application.agents.agent import ground_direction

        ground_direction(d, turn.hint, turn.profile)
        if turn.profile.source == "本品包装识别" and not turn.hint.name:
            d.name = ""
        if not turn.text:
            d = turn.hint.model_copy(deep=True)
        d.name = d.name or turn.hint.name
        rules = turn.recall.rules
        if rules.palette:
            d.style = STYLES[rules.palette]
        elif turn.hint.style:
            d.style = turn.hint.style
        if rules.strategy:
            d.strategy = rules.strategy
        d.selling_points = d.selling_points or turn.hint.selling_points
        # 用户明确指定的文案、目标图或隐藏要求始终优先。
        if turn.hint.headline or turn.hint.subtitle is not None or turn.hint.hide_text:
            d.target = turn.hint.target
            d.headline = turn.hint.headline
            d.subtitle = turn.hint.subtitle
            d.hide_text = turn.hint.hide_text
    if action == "show":
        shot = next(s for s in turn.plan.shots if s.kind == d.target)
        d.answer = f"这是{turn.plan.profile.name}最新一版的{shot.label}。"
        turn.final = d
        result["detail"] = shot.label
        return {"图片": shot.label}
    if d.target == Kind.WHITE:
        if (d.headline or d.subtitle is not None) and not d.hide_text:
            raise StudioError("白底主图保持无字，请指定其他图片。")
        d.hide_text = False
    if action == "revise":
        if d.scene_prompt:
            d.style = d.style or turn.plan.brief.style
        if not (
            d.style
            or d.name
            or d.selling_points
            or d.headline
            or d.subtitle is not None
            or d.hide_text
        ):
            styles = list(Style)
            d.style = styles[(styles.index(turn.plan.brief.style) + 1) % len(styles)]
    turn.job_id = turn.trace.id if turn.queued else uuid.uuid4().hex
    turn.studio.store.create(turn.job_id)
    try:
        queued = time.monotonic()

        def scheduled():
            with stage(
                "render.execute",
                job_id=turn.job_id,
                queue_ms=round(1000 * (time.monotonic() - queued)),
            ):
                render(turn, d, proposals)

        if turn.queued:
            scheduled()
        else:
            turn.studio.pool.submit(copy_context().run, scheduled).result()
    except Exception as exc:
        logger.warning("制图 %s 失败 %s", turn.job_id, type(exc).__name__)
        if turn.queued:
            raise
        msg = str(exc) if isinstance(exc, StudioError) else "图片处理失败，请检查底图或本地存储。"
        turn.studio.store.update(turn.job_id, "failed", 0, msg)
        raise StudioError(msg) from None
    if action == "create":
        d.answer = "已完成四张商品图。可以点开任意一张查看大图，或继续告诉我需要调整的地方。"
    else:
        d.answer = (
            "已按你的描述重新生成场景背景。"
            if d.scene_prompt
            else "已切换为" + SCENE_NAMES[d.style] + "。"
            if d.style
            else "已根据要求更新套图。"
        ) + "上一版仍保留在对话中。"
    result["detail"] = "4 张商品图 · 1600 × 1600 px"
    if action == "create" and turn.recall.sources:
        turn.trace.memory = {"sources": list(turn.recall.sources), "choices": turn.recall.labels()}
        result["detail"] += " · 设计记忆 · " + turn.recall.labels()
    job = turn.studio.store.get(turn.job_id)
    if job and job.get("plan"):
        if action == "create" and (strategy := job["plan"].marketing):
            if strategy.cases:
                result["detail"] += f" · 检索 {len(strategy.cases)} 条广告案例"
            if strategy.research and strategy.research.sources:
                hits = sum(h.kind == "评价" for h in strategy.research.sources)
                result["detail"] += f" · {hits} 条评价线索" if hits else " · 已核对商品资料"
            if strategy.selling and (process := strategy.selling.process):
                result["detail"] += (
                    f" · 商品取证{process.observation} · 文案创作{process.writing} · {strategy.selling.reviewer}"
                )
            elif strategy.copy_model != "未调用":
                result["detail"] += " · 视觉文案" + strategy.copy_model
            if strategy.selling and strategy.selling.choice:
                result["detail"] += " · 卖点文案选用" + strategy.selling.choice
            elif strategy.review_score is not None:
                result["detail"] += f" · 文案评审选用{strategy.selected}"
            result["detail"] += f" · 比较 {strategy.groups} 组文案 · {strategy.emotion}"
        review = job["plan"].review
        if review:
            result["detail"] += " · " + review.summary
            if review.status in {"edited", "manual"}:
                result["status"] = "warning"
                d.answer += review.summary
            elif review.changes:
                d.answer += review.summary
        source = job["plan"].source
        if source and source.food:
            d.answer += source.note
            result["detail"] += " · " + source.note
        check = job["plan"].scene_checks.get(Kind.SCENE)
        if check and not check.accepted and (action == "create" or d.style):
            notice = "、".join(check.reasons) + "，已改用本地背景。"
            result.update(status="warning", detail=notice + " " + result["detail"])
            d.answer += notice
    if turn.recovery_note:
        result.update(status="warning", detail=turn.recovery_note + " " + result["detail"])
        d.answer = turn.recovery_note + d.answer
    turn.final = d
    return {"状态": "完成", "张数": 4}
