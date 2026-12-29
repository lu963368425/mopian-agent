"""Rebuild a bounded task graph from verified observations, never model-provided permissions."""

from dataclasses import dataclass, field

from app.domain.design.models import Kind, StudioError


@dataclass
class Graph:
    edges: dict = field(default_factory=dict)

    def add(self, node, *parents):
        if node in self.edges or any(p not in self.edges for p in parents):
            raise StudioError("任务图含重复节点或未知依赖。")
        self.edges[node] = parents
        return node

    def ready(self, done):
        return [
            n for n, deps in self.edges.items() if n not in done and all(d in done for d in deps)
        ]


def references(turn):
    """Only pending nodes. A new search changes the legal analysis frontier."""
    graph = Graph()
    local = list(turn.vector_pending)
    for key in local:
        graph.add(key)
    sources = bool(turn.sources and not turn.batch)
    if sources:
        graph.add("search_products", *local)
    if local or sources or turn.batch or turn.hits:
        graph.add("analyze_references", *graph.edges)
    return graph


def plan_guided(turn, run):
    graph = references(turn)
    ready = graph.ready(set())
    if not ready:
        return None
    thin = False
    if "search_designs" in ready and any(o["tool"] == "search_subjects" for o in turn.observations):
        from app.application.usecases.discovery import MIN_SUBJECTS, coverage

        n, _ = coverage(turn.hits, turn._local_category())
        thin = n < MIN_SUBJECTS
    action = run.supervisor.propose(tuple((item, "") for item in ready), thin=thin)
    name, _ = action.task
    params = {}
    if action.expand:
        params["top_k"] = 6
        run.record("expand_design", "同类主体不足，扩大设计库召回至 6 张", list(graph.edges))
    if name == "search_products":
        run.record("supplement", "在本轮允许的范围内补充商品参考", list(graph.edges))
    if name == "analyze_references" and not turn.sources and turn.hits:
        run.record("local_evidence", "使用已召回的参考图，停止追加检索", list(graph.edges))
    return name, params


def reflect(turn, name, summary, run):
    """Only registered tool results reach here. Never create a new remote capability."""
    if name == "inspect_product":
        chain = list(references(turn).edges)
        if not turn.read_only and not turn.blocked_sources:
            chain.append("create_product_set")
        run.record(
            "plan", "仅分析，不生成作品" if turn.read_only else "按底图与本轮检索设置规划", chain
        )
    elif name.startswith("search_") and not summary["候选图数"]:
        next_nodes = list(references(turn).edges)
        if turn.hits or turn.batch:
            msg = "本路未命中，保留其他来源的候选"
        elif next_nodes:
            msg = "本路未命中，尝试剩余的可用来源"
        else:
            msg = "没有可用参考，跳过参考分析"
        run.record("empty", msg, next_nodes)
    elif name == "analyze_references" and not summary["入选图数"]:
        run.record("no_selection", "参考未通过筛选，不采用本批素材", list(references(turn).edges))


def design_graph(tools):
    """Rebuild after each checkpoint. Execute ready nodes serially against one mutable plan."""
    plan = tools.plan
    graph = Graph()
    source = graph.add(("verify_source", ""))
    inputs = [graph.add(("plan_campaign", ""), source)]
    if tools.extras:
        inputs.append(graph.add(("verify_materials", ""), source))
    if tools.prod.edition >= 13 and ("direct_shots", "") not in tools.done:
        inputs = [graph.add(("edit_campaign", ""), *inputs)]
        if tools.prod.selling_version:
            inputs = [graph.add(("selling_copy", ""), *inputs)]
    stage = graph.add(("direct_shots", ""), *inputs)
    if plan.brief.mode == "model":
        stage = graph.add(("generate_plate", ""), stage)
        if Kind.SCENE in plan.scene_checks:
            stage = graph.add(("screen_plate", ""), stage)
    first = {"graphic": Kind.FEATURE, "editorial": Kind.DETAIL}.get(tools.prod.strategy, Kind.SCENE)
    completed = []
    for shot in sorted(plan.shots, key=lambda s: s.kind != first):
        k = shot.kind
        if k == Kind.WHITE:
            completed.append(graph.add(("compose_white", k), stage))
            continue
        node = graph.add(("compose_candidates", k), stage)
        node = graph.add(("evaluate_layout", k), node)
        if tools.pending.get(k):
            node = graph.add(("repair_layout", k), node)
        completed.append(node)
    if (
        plan.creative
        and hasattr(getattr(tools.renderer, "judge", None), "campaign")
        and all((tools.folder / f"{k}.jpg").is_file() for k in Kind)
    ):
        completed = [graph.add(("review_campaign", ""), *completed)]
    if plan.brief.mode == "model":
        graph.add(("review_exports", ""), *completed)
    return graph
