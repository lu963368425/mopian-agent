"""正向案例只选一个，负反馈按维度合并。本轮显式要求始终优先。"""

import hashlib
import re
from dataclasses import dataclass, field

from app.application.design.scenery import PALETTES
from app.domain.catalog.snacks import SNACK, snack_type
from app.domain.design.models import Kind, Style
from app.domain.retrieval.references import category_for
from app.domain.session.memory import Example, Rules

LABELS = {
    "palette": {
        "amber": "暖金",
        "jade": "薄荷绿",
        "lagoon": "湖蓝",
        "cobalt": "冰蓝",
        "oat": "米白",
        "rose": "粉色",
        "citrus": "黄青",
    },
    "anchor": {"left": "主体靠左", "right": "主体靠右", "center": "主体居中"},
    "face": {"heavy": "粗黑标题", "brush": "手写标题", "display": "紧凑字体", "book": "常规字体"},
    "strategy": {"studio": "摄影棚", "graphic": "动感海报", "editorial": "杂志编排"},
    "series": {"unified": "统一风格", "varied": "多样风格"},
    "copy_mode": {"title": "只留主标题", "none": "不加文字"},
    "props": {"minimal": "无道具"},
}
STYLES = {
    "amber": Style.WARM,
    "oat": Style.WARM,
    "rose": Style.WARM,
    "jade": Style.GARDEN,
    "citrus": Style.GARDEN,
    "lagoon": Style.COOL,
    "cobalt": Style.COOL,
}


def category(profile):
    key = category_for(profile.name, profile.category) or profile.category
    if key == SNACK:
        snack = snack_type(profile.name)
        return snack.form or snack.kind or key
    if key in {"未确认", "商品", "日常好物", "其他", ""}:
        return ""
    return key.casefold()


def subject_key(image):
    """按行分块复用实物校验摘要，避免复制一整张解码后的大图。"""
    key = hashlib.sha256()
    for y in range(0, image.height, 128):
        with image.crop((0, y, image.width, min(image.height, y + 128))) as strip:
            key.update(strip.tobytes())
    return key.hexdigest()


def snapshot(plan, vote):
    production = plan.production
    chosen = production.candidates.get("scene", []) if production else []
    scene = chosen[0] if chosen else None
    art = scene.treatment if scene else None
    palette = (production.locked_palette if production else None) or (
        art.composition.palette
        if art and art.composition
        else scene.frame.stage.palette
        if scene and scene.frame and scene.frame.stage
        else production.shoot.palette
        if production and production.shoot
        else {Style.WARM: "amber", Style.GARDEN: "jade", Style.COOL: "cobalt"}[plan.brief.style]
    )
    titles = [s.text for s in plan.shots if s.kind != Kind.WHITE]
    copies = (
        "none"
        if not any(titles)
        else "title"
        if all(t and not t.subtitle for t in titles)
        else None
    )
    rules = Rules(
        palette=palette if palette in STYLES else None,
        face=art.face if art and any(titles) else None,
        anchor=scene.anchor if scene else None,
        strategy=production.strategy if production and production.strategy != "auto" else None,
        series="unified" if production and production.unified else None,
        copy_mode=copies,
    )
    w, h = plan.profile.original_size
    if plan.source:
        x, y, r, b = plan.source.package
        w, h = r - x, b - y
    scores = (
        [rows[0].score for rows in production.candidates.values() if rows] if production else []
    )
    report = plan.marketing.selling if plan.marketing else None
    feature = next((s.text for s in plan.shots if s.kind == Kind.FEATURE), None)
    voice = ""
    if (
        report
        and vote.reason in {"copy_like", "copy_dislike"}
        and any(v.voice == report.choice and v.text == feature for v in report.voices)
    ):
        voice = report.choice
    return Example(
        voice=voice,
        scope=vote.scope,
        job=vote.job,
        reason=vote.reason,
        category=category(plan.profile),
        subject_key=plan.source.cutout_sha256 if plan.source else "",
        ratio=max(1, w) / max(1, h),
        quality=min(1, max(0, sum(scores) / len(scores) / 100)) if scores else 0,
        rules=rules,
    )


@dataclass
class Recall:
    rules: Rules = field(default_factory=Rules)
    sources: tuple[str, ...] = ()
    example: str = ""
    unavailable: bool = False
    voice_scores: dict[str, int] = field(default_factory=dict)

    def labels(self):
        return "、".join(LABELS[k][v] for k, v in self.rules.values_set().items())


def explicit_fields(text, hint):
    blocked = set()
    if (
        hint.style
        or any(word in text for word in PALETTES)
        or re.search(
            r"色调|配色|[红橙黄绿青蓝紫黑白灰金银粉棕褐暖冷]色|黑白|深色|浅色|色系|换个风格|国风|复古|波普",
            text,
        )
    ):
        blocked.add("palette")
    if re.search(r"(?:商品|主体|包装)(?:位置)?(?:放在|偏|靠|居|放)?[左右中]|靠[左右]|居中", text):
        blocked.add("anchor")
    if re.search("字体|书法|毛笔|粗体|手写|大字|大标题|粗黑|楷书|黄油体|中黑|特黑", text):
        blocked.add("face")
    if re.search("摄影|影棚|动感|杂志|平面|编辑风|撞色|波普", text):
        blocked.add("strategy")
    if (
        hint.headline
        or hint.subtitle is not None
        or hint.hide_text
        or re.search(r"文案|文字|标题|无字|加字|写上|卖点[是为：:]|标语", text)
    ):
        blocked.add("copy_mode")
    if re.search("统一|一致|不同风格|多样|多种风格|各不相同|多变", text):
        blocked.add("series")
    if re.search("道具|摆盘|碗|纸船|纸托|装饰|散落|散装|食物|只展示包装", text):
        blocked.add("props")
    return blocked


def select(memory, profile, subject, text, hint, available):
    if not memory.enabled or re.search(
        r"(?:不(?:要)?(?:使用|用|参考|读取|沿用)|忽略|跳过|关闭)(?:我的)?(?:设计|长期|之前的|历史)?(?:记忆|偏好)|不参考历史",
        text,
    ):
        return Recall()
    key = category(profile)
    ratio = subject.width / subject.height
    blocked = explicit_fields(text, hint)
    # 类目和品牌先精确过滤，按主体宽高比、实测排版分以及反馈新旧排序。
    candidates = []
    votes = {}
    avoid = {}
    corrections = {}
    eligible = [v for v in memory.feedback if v.scope == memory.active]
    # 类目不明时只有完全相同的主体能触发反馈，两个未知商品不会互相借用设计。
    identity = (
        subject_key(subject)
        if any(v.subject_key and (not key or not v.category) for v in eligible)
        else ""
    )
    for i, item in enumerate(eligible):
        if key and item.category:
            if key != item.category:
                continue
        elif not identity or item.subject_key != identity:
            continue
        if item.reason in {"copy_like", "copy_dislike"}:
            if item.voice and available(item.job):
                votes[item.voice] = votes.get(item.voice, 0) + (
                    1 if item.reason == "copy_like" else -1
                )
            continue
        if item.reason == "like":
            fit = min(ratio, item.ratio) / max(ratio, item.ratio)
            if fit >= 0.48:
                candidates.append((0.55 * fit + 0.35 * item.quality + 0.10 / (1 + i), item))
        elif item.reason == "less_props":
            corrections["props"] = "minimal"
        elif item.reason == "less_text":
            corrections.setdefault("copy_mode", "none" if item.rules.copy_mode else "title")
        elif value := getattr(item.rules, item.reason):
            avoid.setdefault(item.reason, set()).add(value)

    controls = {}
    sources = {}

    def merge(data, name):
        for k, v in data.items():
            if k not in blocked:
                controls[k] = v
                sources[k] = name

    example = ""
    for _, item in sorted(candidates, key=lambda x: x[0], reverse=True):
        if available(item.job):
            merge(item.rules.values_set(), "同类佳作")
            example = item.job
            break
    for k, excluded in avoid.items():
        if controls.get(k) not in excluded and k in controls:
            continue
        controls.pop(k, None)
        sources.pop(k, None)
        choice = next((v for v in LABELS[k] if v not in excluded), None)
        if choice:
            corrections[k] = choice
    merge(corrections, "反馈")
    merge(memory.personal.values_set(), "个人偏好")
    if memory.active:
        merge(memory.current().values_set(), "品牌规范")
    labels = tuple(dict.fromkeys(sources.values()))
    weights = {k: max(-3, min(3, 2 * v)) for k, v in votes.items() if v}
    return Recall(
        Rules(**controls), labels, example if "同类佳作" in labels else "", voice_scores=weights
    )


def apply_rules(plan, rules):
    """在分镜生成之后、候选渲染之前锁定构图。所有安全和实物检查仍正常执行。"""
    prod = plan.production
    if rules.face:
        prod.title_face = rules.face
    if rules.anchor:
        prod.locked_anchor = rules.anchor
    for shot in plan.shots:
        if shot.kind == Kind.WHITE:
            continue
        frame = getattr(plan.creative.story, shot.kind)
        if rules.palette and frame.stage:
            frame.stage = frame.stage.model_copy(update={"palette": rules.palette})
        if rules.anchor:
            frame.anchor = rules.anchor
        if rules.copy_mode == "none":
            shot.text = None
        elif rules.copy_mode == "title" and shot.text:
            shot.text.subtitle = ""
