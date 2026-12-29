"""海报文案终审。只在已知品类扩写，保留原案作为候选和分数下限。"""

import re
import tomllib
from functools import cache
from itertools import combinations, product
from pathlib import Path

from app.application.design.copy_identity import styling
from app.application.design.copywriting import category
from app.application.design.marketing import FILLER, RISK, ROLES, bigrams, clean, phrase
from app.application.evaluation.copy_review import FOCUS, anchor_for, review_copy
from app.domain.design.models import Copy, EditorialReview, Kind

PLACEHOLDER = re.compile(
    "看指针走一格|今天穿哪件|行李里的这一角|还赶得上吗|还有几格|露个圆|近看设计|这一件|那一件|看这里|看一眼|看哪里|拉近看|换个角度|印象$|"
    "有个性|的细节|小心思|随心搭|留意画面|换个距离|看看整体|看细节|细节近赏|怎么搭|挑你喜欢|搭得来吗"
)
GENERIC = re.compile(
    r"(?:把|让).{0,5}(?:灵感|心情|今天|沿途|时光|主角)|(?:给|为).{0,4}换.{0,3}(?:心情|颜色|表情)|"
    r"抬腕.{0,4}读时|(?:留给|藏在)(?:沿途|背面)|穿搭的最后|(?:共享|分享)歌单|时间有了角度|"
    r"穿得越简单|穿搭还有|工位换个|也能搭配|一个人吃饭|也有听书角|打破沉闷|过闸，不用倒手"
)
AVOID = re.compile("不要|别写|不提|避免|不想(?:要|写|提|看到)|拒绝|不是|不需要|不加|不要出现")


@cache
def book():
    path = Path(__file__).resolve().parents[3] / "knowledge/editorial.toml"
    return tomllib.loads(path.read_text("utf-8"))


def propose(plan, role):
    key = category(plan.profile)
    cue = plan.marketing.cue
    if not key or key == "未确认" or plan.marketing.basis == "用途待核对":
        return
    library = book()
    angles = library["angles"]
    if plan.profile.color in ("红色", "粉色", "暖棕色") and key in library["evening"]:
        angles = library["evening"]
    variants = library[role.value + "s"]
    # 有本品细节时，让两份有依据的稿件竞争。品类通用句只补空位。
    matches = [variants[tag] for tag in (*plan.marketing.visual_facts, cue) if tag in variants]
    for line in dict.fromkeys(matches):
        title, note = line.split("｜")
        yield "本品特写", Copy(headline=title, subtitle=note)
    if not matches and key in angles:
        title, note = angles[key][ROLES.index(role)].split("｜")
        if not GENERIC.search(title + note):
            yield "使用情境", Copy(headline=title, subtitle=note)


def language_score(lines, facts=()):
    """单独评价句间信息增量与可读性，既不奖励字数也不看候选来源。"""
    score = 0
    reasons = set()
    for role, pair in lines.items():
        head, sub = pair.headline, pair.subtitle
        if PLACEHOLDER.search(head) or PLACEHOLDER.search(sub):
            score -= 6
            reasons.add("替换空泛指示")
        if GENERIC.search(head + sub):
            score -= 9
            reasons.add("替换可套用的口号")
        match = anchor_for(pair, facts)
        if role == Kind.FEATURE:
            if match:
                score += 8 + 3 * bool(anchor_for(Copy(headline=head), facts))
            elif any(facts):
                score -= 6
                reasons.add("卖点需要指向本品")
        elif match:
            score += 2
        if role != Kind.FEATURE and facts:
            # 比对具体词组，如瓶身、莓紫、指针。模型初稿和本地稿按同一尺度判断。
            tokens = bigrams(facts[0])
            score += min(5, 2 * len(tokens & bigrams(phrase(pair))))
        if role == Kind.DETAIL and FOCUS.search(head):
            score += 2
        if not sub or clean(head) in clean(sub):
            score -= 3
            reasons.add("补充副句信息")
        if not 3 <= len(clean(head)) <= 10 or len(sub) > 18:
            score -= 2
            reasons.add("控制行宽")
    for a, b in combinations(lines.values(), 2):
        overlap = bigrams(phrase(a)) & bigrams(phrase(b))
        if (
            len(overlap) >= 2
            or a.headline == b.headline
            or a.subtitle[-2:] == b.subtitle[-2:]
            and len(a.subtitle) > 2
        ):
            score -= 4
            reasons.add("减少跨图复述")
    repeated = {
        clean(a.headline)[:2]
        for a, b in combinations(lines.values(), 2)
        if clean(a.headline)[:2] == clean(b.headline)[:2]
    }
    if repeated:
        reasons.add("变化句式")
        score -= 3
    return score, sorted(reasons)


def edit_campaign(plan, request="", direction=None, evidence=None, *, repair=None, cutout=None):
    m = plan.marketing
    shots = {s.kind: s for s in plan.shots if s.kind in ROLES and s.text}
    if not m or (repair and not m.editorial):
        return "保留原有图文设置"
    current = {k: s.text for k, s in shots.items()}
    board = plan.production.director if plan.production else None
    if (
        board
        and board.color
        and not repair
        and not any(
            (
                m.cue,
                m.visual_facts,
                m.label_fact,
                plan.brief.selling_points,
                m.written_roles,
                AVOID.search(request),
                m.research and m.research.conflicts,
                m.basis in ("用途待核对", "用户需求"),
            )
        )
    ):
        from app.application.design.buying import reason_pair

        if reason_pair(board.color, (), category(plan.profile)):
            m.visual_facts.append(board.color)
    facts = tuple(filter(None, (*m.visual_facts, m.cue)))
    specific = [f for f in facts if f in book()["features"]]

    if len(current) != len(ROLES):
        return "未补写用户隐藏的文字"
    protected = {
        k for k, source in m.evidence.items() if source in ("用户卖点", "包装文字", "商品资料")
    }
    if plan.brief.selling_points:
        protected.add(Kind.FEATURE)
    if direction and (direction.headline or direction.subtitle is not None or direction.hide_text):
        protected.add(direction.target)
    if evidence:
        if evidence[1]:
            protected.add(Kind.SCENE)
        if evidence[2]:
            protected.add(Kind.FEATURE)
    if plan.campaign and plan.source and plan.source.particles:
        protected.add(Kind.DETAIL)
    if m.basis == "用途待核对" and not repair and not protected and not m.written_roles:
        for shot in shots.values():
            shot.text = None
        m.editorial = EditorialReview(reasons=["用途待核对"], protected=list(ROLES))
        return "商品用途待核对，保留实物图，不附加推测性文案"
    if repair and m.editorial:
        protected.update(m.editorial.protected)
    # 保留明确指定的语境、用户排除的题材及审核过的模型创作。成品反馈只允许替换被点名的一格。
    restrict = bool(AVOID.search(request)) or m.basis in ("用途待核对", "用户需求")
    if restrict:
        prior_locks = protected.copy()
        protected.update(ROLES)
        if (
            m.basis == "用户需求"
            and not AVOID.search(request)
            and specific
            and Kind.FEATURE not in prior_locks
            and not plan.brief.selling_points
            and not (direction and direction.target == Kind.FEATURE)
        ):
            protected.discard(Kind.FEATURE)
    mandatory = protected.copy()
    if not repair:
        model_roles = ROLES if m.selected in ("主模型", "视觉模型") else m.written_roles
        for k in model_roles:
            if PLACEHOLDER.search(phrase(current[k])) or GENERIC.search(phrase(current[k])):
                continue
            if k == Kind.FEATURE and specific and not anchor_for(current[k], specific):
                continue
            protected.add(k)
    else:
        protected.update(k for k in ROLES if k != repair)
    locks = {k: current[k] for k in ROLES if k in protected}
    accent = (
        styling(category(plan.profile), cutout)
        if not repair
        and Kind.DETAIL not in protected
        and Kind.DETAIL not in m.evidence
        and not (plan.profile.foreground and plan.profile.foreground.restored)
        else None
    )
    choices = []
    for k in ROLES:
        values = [("初稿", current[k])]
        if k not in protected:
            for origin, pair in propose(plan, k):
                if pair != current[k] and not (
                    RISK.search(phrase(pair)) or FILLER.search(phrase(pair))
                ):
                    values.append((origin, pair))
        if accent and k == Kind.DETAIL:
            values.append(("实拍配色", accent[1]))
        choices.append(values)
    audit = EditorialReview(protected=[k for k in ROLES if k in mandatory])
    # 任何来源都必须实际写出本品线索；只标记为“特写”不算证据。
    candidates = [anchor_for(pair, specific) for _, pair in choices[ROLES.index(Kind.FEATURE)]]
    required = (
        next((fact for fact in specific if fact in candidates), "")
        if Kind.FEATURE not in protected
        else ""
    )
    best = None
    for variant in product(*choices):
        audit.combinations += 1
        lines = {k: v[1] for k, v in zip(ROLES, variant, strict=True)}
        sources = {k: v[0] for k, v in zip(ROLES, variant, strict=True)}
        verdict = review_copy(lines, locks, (*facts, *plan.profile._copy_cues))
        quality, reasons = language_score(lines, facts)
        score = verdict.score + quality
        if accent and accent[0] in phrase(lines[Kind.DETAIL]):
            score += 4
        if lines == current:
            audit.before = score
            audit.reasons = reasons
        mismatch = required and anchor_for(lines[Kind.FEATURE], specific) != required
        if verdict.reason or mismatch or (repair and lines == current):
            audit.rejected += 1
            continue
        # 证据优先。新候选不得抹掉已识别的具体线索，除非仍基于同一线索改写。
        if any(sources[k] == "使用情境" and k in m.evidence for k in ROLES):
            audit.rejected += 1
            continue
        specificity = sum(bool(anchor_for(pair, facts)) for pair in lines.values())
        # 同等语言质量优先本品细节，再按消费者困扰和用语匹配，最后保持原案。
        fit = sum(len(bigrams(phrase(p)) & bigrams(m.pain + m.emotion)) for p in lines.values())
        rank = (score, specificity, fit)
        if best is None or rank > best[0]:
            best = rank, lines, sources
    audit.after = audit.before
    if best:
        rank, lines, audit.selected = best
        audit.after = rank[0]
        for k, pair in lines.items():
            shots[k].text = pair
            if audit.selected[k] == "实拍配色" and accent:
                audit.anchors[k] = "底图配色 · " + accent[0]
            if audit.selected[k] == "本品特写":
                m.evidence[k] = "主体外观线索"
    for k, shot in shots.items():
        origin = m.evidence.get(k)
        if origin == "包装文字":
            label = m.label_fact
            if label == "镜头全包" and "直边" in phrase(shot.text):
                label += "、直边"
            audit.anchors[k] = "底图文字" + (" · " + label if label else "")
            if match := anchor_for(shot.text, facts):
                audit.anchors[k] += "　外观 · " + match
        elif origin == "商品资料":
            audit.anchors[k] = "同款资料 · " + m.label_fact
        elif origin == "用户卖点":
            audit.anchors[k] = origin
        elif anchor := anchor_for(shot.text, facts):
            audit.anchors[k] = anchor
        elif origin == "主体外观线索" and k == Kind.FEATURE and k not in mandatory:
            # 初稿由外观延伸出的使用场景不等于实物依据。
            m.evidence.pop(k)
    # 若只有品类和想象的使用场景，撤掉自动凑出的卖点。保留实拍和用户明确要求。
    if (
        not repair
        and not required
        and not m.visual_facts
        and not m.cue
        and m.basis == "场景假设"
        and Kind.FEATURE not in protected
        and not plan.campaign
        and Kind.FEATURE not in m.evidence
        and not m.written_roles
    ):
        shots[Kind.FEATURE].text = None
        audit.reasons.append("缺少本品卖点依据")
        audit.selected.pop(Kind.FEATURE, None)
        audit.protected.append(Kind.FEATURE)
        plan.profile.warnings.append(
            "底图未能核实具体卖点，卖点图已保留实物。可补充一个真实特点后改写。"
        )
    if not repair:
        m.editorial = audit
    elif best and m.editorial:
        m.editorial.selected[repair] = audit.selected[repair]
        m.editorial.anchors = audit.anchors
        m.editorial.after = audit.after
        m.editorial.reasons.append("成品文案返工")
    changed = sum(s.text != current[k] for k, s in shots.items())
    if not changed:
        return f"核对 {audit.combinations} 组文案，保留已选内容"
    return f"比较 {audit.combinations} 组文案，精修 {changed} 张 · 使用场景、购买理由、实物细节"
