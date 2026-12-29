"""仅保存继续规划所需的业务状态。连接、全量向量索引和模型密钥在 Worker 中重新绑定。"""

from app.application.retrieval.semantic_search import Query
from app.domain.design.models import StudioError

TURN_FIELDS = (
    "profile",
    "subject",
    "idea",
    "hint",
    "recall",
    "search_terms",
    "vision_checked",
    "ingestion",
    "vector_pending",
    "hits",
    "sources",
    "batch",
    "study",
    "previous",
    "observations",
    "recovery_note",
    "mode",
    "final",
    "job_id",
)


def save_turn(registry, label, choice=None):
    run = registry.harness
    cp = run.checkpoints
    if not cp:
        return
    t = registry.turn
    director = registry.director
    query = t.semantic_query
    state = {
        "turn": {name: getattr(t, name) for name in TURN_FIELDS},
        "packaging": t.profile._packaging if t.profile else None,
        "copy_cues": t.profile._copy_cues if t.profile else (),
        "query": {
            k: getattr(query, k)
            for k in (
                "visual",
                "category",
                "explicit",
                "intent",
                "kind",
                "basis",
                "form",
                "support",
            )
        }
        if query
        else None,
        "multi_query": getattr(query, "multi", None),
        "choice": choice,
        "plan": director.plan if director else None,
        "queued": director.queued if director else [],
        "previous_plan": t.plan if t.prior else None,
    }
    cp.save(run, "turn", label, state, t.folder, completed=choice is None)


def restore_turn(registry, director=None):
    registry.director = director
    run = registry.harness
    t = registry.turn
    if not run.checkpoints:
        return None
    state = run.checkpoints.load(run, "turn", t.folder)
    if not state:
        return None
    for name in TURN_FIELDS:
        setattr(t, name, state["turn"][name])
    if t.profile:
        t.profile._packaging = state["packaging"]
        t.profile._copy_cues = tuple(state.get("copy_cues", ()))
    if t.prior:
        t.plan = state["previous_plan"]
    if state["query"]:
        index = t.studio.library.index if t.studio.library else None
        snapshot = index.current() if hasattr(index, "current") and t.vector_pending else None
        if t.vector_pending and snapshot is None:
            raise StudioError("恢复检索所需的语义索引不可用，请检查本地向量库。")
        t.semantic_query = Query(**state["query"], backend=snapshot, multi=state.get("multi_query"))
    if director:
        director.plan = state["plan"]
        director.queued = state["queued"]
    return state["choice"]
