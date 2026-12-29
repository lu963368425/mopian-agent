"""商品检索、召回合并和参考图分析。"""

import logging
from dataclasses import replace

from app.application.retrieval.research import Candidates, ReferenceSearch
from app.application.tools.product_tools import (
    PLATFORMS,
)
from app.application.usecases.discovery import coverage, enough
from app.domain.catalog.discovery import QUERIES, SearchTerms
from app.domain.retrieval.references import IngestionReport, category_for
from app.domain.retrieval.visual import SPACES

logger = logging.getLogger(__name__)


def vector(turn, name, data, result):
    space = turn.vector_pending.pop(name)
    label = SPACES[space]
    category = turn._local_category()
    turn.trace.progress(22, f"正在检索{label}")
    try:
        hits = turn.studio.library.search(
            space,
            turn.subject if space == "subject" else turn.image,
            category,
            data.top_k,
            turn.hint.style or getattr(data, "style", None),
            same_category=turn.discovery or bool(category and category not in QUERIES),
            **({"context": turn.semantic_query} if turn.semantic_query is not None else {}),
        )
    except Exception as exc:  # noqa: BLE001 - 单库故障允许继续使用其他来源
        logger.warning("向量检索不可用 %s", type(exc).__name__)
        result.update(status="warning", detail=f"{label}暂不可用")
        hits = []
    if turn.discovery and not category and space == "subject" and hits:
        # 未知品类只在高分且没有相近的异类候选时确认，避免误搜和污染图库。
        first = hits[0]
        if (
            first.clip_cosine is None
            and first.score >= 0.93
            and not first.asset.demo
            and all(
                h.asset.category == first.asset.category or first.score - h.score >= 0.04
                for h in hits[1:]
            )
        ):
            category = category_for(first.asset.category)
            if not category:
                try:
                    turn.search_terms = SearchTerms(category=first.asset.category)
                    category = turn.search_terms.category
                except ValueError:
                    pass
            if category:
                turn._set_category(category)
                hits = [h for h in hits if h.asset.category == category]
    if turn.discovery and not category:
        hits = []
    if not hits:
        status = "unavailable" if result["status"] == "warning" else "empty"
        result["detail"] = result["detail"] or "没有符合品类和相似度要求的参考图"
        if turn.require_search and not (
            turn.vector_pending or turn.hits or turn.batch or turn.study or turn.sources
        ):
            turn.study = Candidates(
                category, status=status, message=result["detail"] + "，已按底图独立设计。"
            ).empty()
        return {"来源": label, "状态": status, "候选图数": 0}
    turn.hits.extend(hits)
    demo = "示例 · " if hits[0].asset.demo else ""
    metric = "最高融合分" if hits[0].clip_cosine is not None else "最高余弦相似度"
    if "rrf+" in hits[0].encoder:
        metric = "最高 RRF 融合分"
    result["detail"] = f"{demo}{len(hits)} 张候选 · {metric} {hits[0].score:.3f}"
    if hits[0].design_quality is not None:
        result["detail"] += f" · 首图美学分 {hits[0].design_quality * 100:.0f}/100"
    if (
        (turn.discovery or turn.search_mode == "auto")
        and turn.sources
        and not turn.vector_pending
        and not turn.restricted
        and enough(turn.hits, category)
    ):
        turn.sources.clear()
        result["detail"] += " · 同类样本充足，跳过联网"
    return {
        "来源": label,
        "状态": "ready",
        "候选图数": len(hits),
        "示例": bool(demo),
        metric: round(hits[0].score, 4),
    }


def search(turn, data, result):
    sources = turn.sources if data.source == "auto" else [data.source]
    market = [s for s in sources if s != "brand"]
    if turn.discovery:
        turn.research = turn.workflow.research
        label = "公开商品检索"
    elif market:
        cfg = replace(
            turn.cfg,
            markets=turn.cfg.markets.model_copy(update={key: key in market for key in PLATFORMS}),
        )
        turn.research = turn.studio.research_for(cfg)
        label = "、".join(PLATFORMS[key] for key in market)
    else:
        turn.research = turn.workflow.research
        label = "品牌店铺"
    profile = turn.profile.model_copy()
    if data.name:
        profile.name = data.name
    turn.trace.progress(24, f"正在检索{label}")
    if turn.discovery:
        category = turn._local_category()
        subjects, designs = coverage(turn.hits, category)
        if turn.search_mode != "web":
            turn.trace.progress(24, f"本地同类主体 {subjects} 款、设计 {designs} 张，正在补充参考")
        turn._recognize_terms(24)
        if turn.search_terms:
            category = turn.search_terms.category
        batch = turn.studio.discovery_for(
            turn.cfg, turn.image, turn.subject, turn.semantic_query
        ).retrieve(category, market, turn.trace.progress, turn.search_terms)
    elif market:
        batch = turn.research.retrieve(profile, turn.subject, market=True, step=turn.trace.progress)
    else:
        batch = turn.research.retrieve(profile, turn.subject, market=False)
    turn.previous = turn.study
    turn.sources = (
        ["brand"]
        if market and not turn.discovery and not turn.restricted and batch.category
        else []
    )
    if batch.gallery:
        turn.batch = batch
        result["detail"] = f"{label} · {batch.count} 件候选商品，{len(batch.gallery)} 张候选图"
        issues = {"unavailable": "暂不可用", "empty": "无匹配", "partial": "部分可用"}
        notes = [p.platform + issues[p.status] for p in batch.reports if p.status in issues]
        if notes:
            if not turn.discovery:
                result["detail"] += " · " + "、".join(notes)
            result["status"] = "warning"
        stats = [r.ingestion for r in batch.reports if r.ingestion]
        if stats:
            total = IngestionReport(
                **{k: sum(getattr(s, k) for s in stats) for k in IngestionReport.model_fields}
            )
            result["detail"] += " · " + total.summary()
            turn.ingestion = total
            if total.failed:
                result["status"] = "warning"
    else:
        turn.study = ReferenceSearch.with_fallback(batch.empty(), turn.previous)
        detail = {
            "unknown": "未识别出可检索的品类",
            "unavailable": "检索服务暂不可用",
            "empty": "没有匹配商品",
        }
        result.update(status="warning", detail=f"{label} · {detail[batch.status]}")
    if turn.discovery and batch.reports:
        result["detail"] += " · " + "；".join(
            f"{r.platform}「{r.query}」{r.message}" for r in batch.reports
        )
        result["detail"] += (
            f" · 向量比对 {sum(r.compared for r in batch.reports)} 张，排除 {sum(r.rejected for r in batch.reports)} 张"
        )
    return {
        "来源": label,
        "品类": batch.category,
        "商品数": batch.count,
        "候选图数": len(batch.gallery),
        "状态": "ready" if batch.gallery else batch.status,
        "平台结果": [
            {
                "平台": p.platform,
                "状态": p.status,
                "数量": p.candidates,
                **({"入库": p.ingestion.summary()} if p.ingestion else {}),
            }
            for p in batch.reports
        ],
    }


def analyze(turn, result):
    turn.trace.progress(31, "正在读取主图与详情图")
    batch = turn.batch or Candidates(turn._local_category())
    if turn.hits:
        batch.vectors = turn.hits
        batch.count += len(turn.hits)
        if not batch.gallery and turn.study:
            batch.reports = turn.study.platforms
            turn.previous = None
    study = (turn.research or turn.workflow.research).analyze(
        batch, turn.subject, turn.folder, turn.trace.progress
    )
    turn.batch = None
    turn.hits = []
    turn.vector_pending.clear()
    from app.application.design.art import analyze_art

    analyze_art(
        study,
        turn.subject,
        turn.folder,
        turn.provider if turn.mode == "model" else None,
        turn.trace.progress,
        request=turn.text,
        design_library=turn.workflow.agent.design_library,
    )
    turn.study = ReferenceSearch.with_fallback(study, turn.previous)
    if turn.discovery and study.status == "ready" and study.platforms:
        study.message = (
            "按品类检索并结合底图筛选，参考图仅用于分析构图、色调和文案结构。"
            if any(not s.library for s in study.samples)
            else "本轮仅选用本地参考，下方列出平台检索结果。"
        )
    if study.status == "ready":
        turn.sources = []
        layout = {"center": "主体居中", "left": "主体靠左", "right": "主体靠右"}[
            study.art.advice.anchor if study.art else study.layout
        ]
        result["detail"] = (
            f"选中 {len(study.samples)} 张 · {layout} · {study.lighting} · {study.copy_type}"
        )
        if study.art:
            if study.art.source == "fallback":
                result["status"] = "warning"
            result["detail"] += " · " + study.composition
    else:
        result.update(status="warning", detail="没有取得可用于设计的参考图")
    return {
        "状态": study.status,
        "入选图数": len(study.samples),
        "构图": study.composition,
        "色调": study.lighting,
        "文案结构": study.copy_type,
    }
