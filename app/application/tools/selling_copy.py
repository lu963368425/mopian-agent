"""生成套图前的独立营销工具。只改卖点展示，用户指定的文字和隐藏设置优先。"""

from collections import Counter

from app.application.design.ad_planning import MODEL_PREFIX, discover_fact, plan_angles
from app.application.design.copy_identity import differentiation, overlap
from app.application.design.copy_revision import decisions, local_revision, reason_score
from app.application.design.copywriting import category
from app.application.design.editorial import AVOID
from app.application.design.marketing import Intent
from app.application.design.selling import drafts, playbook, prioritize, requested_voice
from app.application.evaluation.copy_panel import panel
from app.application.evaluation.selling_review import judge, supports
from app.application.harness.trace import stage
from app.application.retrieval.ad_cases import retrieve
from app.application.retrieval.product_knowledge import topics
from app.domain.design.models import Copy, CopyReference, Kind, SellingReport, VoiceDraft


def selling_copy(
    plan,
    request="",
    direction=None,
    evidence=None,
    copy_mode=None,
    *,
    provider=None,
    weights=None,
    suggested_voice="auto",
    subject=None,
):
    m = plan.marketing
    if not m or not m.editorial:
        return "保留既有文案，未启用自动精修"
    if m.selling:
        return m.selling.note
    report = m.selling = SellingReport(audience=m.audience, concern=m.pain, motive=m.emotion)
    feature = next((s for s in plan.shots if s.kind == Kind.FEATURE), None)

    def finish(note):
        report.note = note
        return note

    if m.basis == "用途待核对":
        return finish("商品用途待核对，跳过自动创作")
    key = category(plan.profile)
    with stage("selling.facts") as span:
        titles = list(
            dict.fromkeys(
                x.title
                for x in (plan.references.samples if plan.references else [])
                if not x.demo and x.title
            )
        )
        facts = report.facts = prioritize(
            [m.label_fact, *m.visual_facts, m.cue], {m.label_fact}, request, titles
        )
        fact = report.primary = facts[0] if facts else ""
        if (
            m.label_fact == "镜头全包"
            and feature
            and feature.text
            and "直边" in feature.text.subtitle
        ):
            facts.append("直边")
        if fact == "自带线" and "USB-C自带线" in plan.profile._copy_cues:
            facts.append("USB-C自带线")
        report.compared = len(titles)
        report.shared = sum(supports(t, fact) for t in titles)
        span.set_attribute("mopian.selling_facts", len(facts))

    # 保护手工输入、隐藏设置、用户偏好，在任何新增取证之前检查。
    observation = None
    if (
        not fact
        and key
        and feature
        and feature.text
        and not requested_voice(request)
        and plan.brief.mode == "model"
        and getattr(provider, "can_plan_ads", False)
        and copy_mode not in ("none", "title")
        and not plan.brief.selling_points
        and Kind.FEATURE not in m.editorial.protected
        and not AVOID.search(request)
        and not (evidence and evidence[2])
        and not (
            direction
            and (
                direction.selling_points
                or direction.hide_text
                or (
                    direction.target == Kind.FEATURE
                    and (direction.headline or direction.subtitle is not None)
                )
            )
        )
    ):
        observation = discover_fact(report, provider, subject, key)
        if not observation:
            return finish("取证" + report.process.observation + "，未进入创作")
        fact = report.primary
        report.shared = sum(supports(t, fact) for t in titles)
    from app.application.design.buying import buying_score, reason_pair

    board = plan.production.director if plan.production else None
    has_reason = board and reason_pair(fact, facts, key)
    angle = playbook().get(fact)
    if angle:
        report.concern, report.motive = angle.concern, angle.motive
    buyer = m.research
    demand = topics().get(buyer.angle) if buyer and buyer.angle and buyer.basis == fact else None
    if demand and not AVOID.search(request):
        report.concern, report.motive = demand.concern, demand.motive
    intent = Intent(m.audience, report.concern, report.motive, angle.cues if angle else ())
    hits = retrieve(
        key,
        intent,
        "" if AVOID.search(request) else request,
        request if AVOID.search(request) else "",
        " ".join(facts),
    )
    report.references = [
        CopyReference(id=h.id, brand=h.brand, page=h.page, move=h.move) for h in hits
    ]
    if not feature or not feature.text or copy_mode == "none":
        return finish("尊重隐藏设置或缺少可核对的卖点，保留实物")
    if (
        plan.brief.selling_points
        or AVOID.search(request)
        or copy_mode == "title"
        or (
            direction
            and (
                direction.selling_points
                or direction.hide_text
                or (
                    direction.target == Kind.FEATURE
                    and (direction.headline or direction.subtitle is not None)
                )
            )
        )
        or (evidence and evidence[2])
        or (Kind.FEATURE in m.editorial.protected and not m.label_fact)
    ):
        return finish("保留指定卖点、包装原话或用户文案限制")
    target = requested_voice(request)
    p8 = bool(
        not target
        and fact
        and key
        and plan.brief.mode == "model"
        and getattr(provider, "can_plan_ads", False)
    )
    if not angle and not p8 and not has_reason:
        return finish("未找到可展开的本品特征，保留已审文案")

    original = feature.text
    constraints = [f for f in facts[1:] if supports(original.headline + original.subtitle, f)]
    siblings = [s.text for s in plan.shots if s.kind in (Kind.SCENE, Kind.DETAIL) and s.text]
    reviewer = (
        provider.judge_ads
        if (
            not target
            and not p8
            and plan.brief.mode == "model"
            and getattr(provider, "can_judge_ads", False)
            and m.copy_model != "未调用"
        )
        else None
    )
    decision = decisions().get(fact)
    with stage("selling.write"):
        proposals = (list(drafts(fact, facts, original, hits)) if angle else []) + [
            ("原稿", original)
        ]
        if demand and demand.pair and demand.facts[0] == fact:
            head, note = demand.pair.split("｜")
            if fact == "镜头全包" and "墨黑底细金纹" in facts:
                head, note = (
                    "看清镜头四周",
                    "镜头区全包，墨黑" + ("直边" if "直边" in facts else "") + "配细金纹",
                )
            proposals.append(("消费场景", Copy(headline=head, subtitle=note)))
        if demand:
            from app.application.design.selling import purchase_pair

            if specific := purchase_pair(demand, fact, facts):
                proposals.append(("购买理由", specific))
        if not target and decision:
            with stage("selling.rewrite") as span:
                correction = local_revision(original, fact, facts, decision)
                if correction and all(correction[0] != text for _, text in proposals):
                    pair, note = correction
                    proposals.append(("定向改写", pair))
                    report.edits["定向改写"] = note
                span.set_attribute("mopian.revised", bool(report.edits))
        if p8:
            reviewer = plan_angles(
                report,
                provider,
                subject,
                plan.profile,
                key,
                hits,
                proposals,
                observation,
                tone=board.tone if board else "",
            )
            if report.process.observation == "与本品依据冲突":
                feature.text = None
                m.editorial.anchors.pop(Kind.FEATURE, None)
                plan.profile.warnings.append(
                    "视觉核对发现卖点冲突，已撤下该图文字，请确认本品信息。"
                )
                return finish("图文依据冲突，仅展示实物")
            if (
                "唇妆试色" in facts
                and "膏体旁有涂抹色块" in facts
                and plan.profile.color == "画面偏红"
                and reviewer
            ):
                proposals.append(
                    (
                        "实物对读",
                        Copy(headline="这抹红，展开看", subtitle="对照膏体与试色，再选唇色"),
                    )
                )
        elif reviewer:
            for i, pair in enumerate(m.visual_drafts):
                if pair not in [text for _, text in proposals]:
                    name = f"视觉创作{i + 1}"
                    proposals.append((name, pair))
                    if i < len(m.draft_edits) and m.draft_edits[i]:
                        report.edits[name] = m.draft_edits[i]
        if board and not target and len(proposals) < 12:
            option = reason_pair(fact, facts, key)
            if option and all(option != t for _, t in proposals):
                proposals.append(("购买情境", option))
    # 风格偏好只在独立评审通过之后生效。检索写法用于匹配使用场景，不作为事实。
    rejected = Counter()
    best = {}
    with stage("selling.review") as span:
        for name, text in proposals:
            from app.application.evaluation.relevance import mismatch

            if reason := mismatch(key, Kind.FEATURE, text, facts):
                rejected[reason] += 1
                if name.startswith(MODEL_PREFIX):
                    reasons = report.process.reasons
                    reasons[reason] = reasons.get(reason, 0) + 1
                continue
            if overlap(
                text.headline + text.subtitle, [v for h in hits for v in (h.excerpt, h.opening)]
            ):
                rejected["与参考广告近似"] += 1
                continue
            verdict = judge(
                text,
                fact=fact,
                facts=facts,
                required=constraints,
                review_terms=demand.terms if demand else (),
                purpose=report.concern
                + report.motive
                + m.audience
                + " ".join(intent.cues)
                + " ".join(h.tags for h in hits),
                siblings=siblings,
                references=[v for h in hits for v in (h.brand, h.excerpt, *h.opening.split("｜"))],
            )
            if verdict.reason:
                if name.startswith(MODEL_PREFIX):
                    counts = report.process.reasons
                    counts[verdict.reason] = counts.get(verdict.reason, 0) + 1
                rejected[verdict.reason] += 1
                continue
            if "USB-C" in text.headline + text.subtitle and fact == "自带线":
                if "USB-C自带线" not in facts:
                    rejected["接口未经证实"] += 1
                    continue
                verdict.scores["具体接口"] = 3
            if decision:
                # 同一动作不再因重复命中人群词、评价词和场景词叠加高分。
                for axis, cap in (("回应顾虑", 2), ("动机契合", 2), ("场景关联", 1)):
                    if axis in verdict.scores:
                        verdict.scores[axis] = min(cap, verdict.scores[axis])
                verdict.scores["场景与选择"] = reason_score(text, decision)
            if name not in best or verdict.score > sum(best[name].scores.values()):
                best[name] = VoiceDraft(voice=name, text=text, scores=verdict.scores)
        report.rejected = dict(rejected)
        if report.process and reviewer:
            report.process.reviewed = sum(name.startswith(MODEL_PREFIX) for name in best)
        panel(report, best, reviewer, {} if target else (weights or {}))
        for draft in best.values():
            draft.scores.update(differentiation(draft.text, facts, siblings))
            if board:
                draft.scores["选购动作"] = buying_score(draft.text, fact)
        if report.process:
            span.set_attribute(
                "mopian.writer_shortlisted", sum(k.startswith(MODEL_PREFIX) for k in best)
            )
        report.edits = {k: v for k, v in report.edits.items() if k in best}
        span.set_attribute("mopian.selling_valid", len(best))
        span.set_attribute("mopian.visual_shortlisted", sum(k.startswith("视觉创作") for k in best))
    if not best:
        feature.text = None
        m.editorial.anchors.pop(Kind.FEATURE, None)
        plan.profile.warnings.append("没有卖点稿通过核验，已撤下自动文案，请核对商品特点。")
        return finish("卖点稿未通过核验，仅展示实物")
    # A role can only break ties between already reviewed drafts. Explicit preferences prevail.
    report.voices = sorted(
        best.values(),
        key=lambda v: (
            "具体接口" not in v.scores,
            -sum(v.scores.values()),
            bool(
                not target
                and not weights
                and suggested_voice in best
                and v.voice != suggested_voice
            ),
            len(v.text.headline),
            v.text.headline,
        ),
    )
    report.voice_locked = bool(target)
    winner = best.get(target) or report.voices[0]
    feature.text = winner.text
    report.choice = winner.voice
    if not m.label_fact:
        m.editorial.anchors[Kind.FEATURE] = fact
    count = len(best) - int("原稿" in best)
    if report.process:
        info = report.process
        return finish(
            f"取证{info.observation}，创作{info.returned}稿，{report.reviewer}，采用{winner.voice}"
        )
    return finish(f"检索 {len(hits)} 条同类案例，{count} 种语气通过评审，采用{winner.voice}")
