"""将参考图转译为受限的版式参数。用户的明确要求在设计建议之后应用。"""

import re

from app.application.design.copywriting import label_cues
from app.application.harness import recovery
from app.domain.catalog.snacks import SNACK, snack_type
from app.domain.design.art import ArtStudy, LayoutAdvice
from app.domain.design.models import Copy, Kind, StudioError, Style
from app.domain.retrieval.references import category_for

LIGHTS = {
    "warm": "柔和暖调",
    "garden": "自然绿调",
    "cool": "清透冷调",
    "contrast": "深色高反差",
    "neutral": "中性柔光",
}
COPY_TYPES = {"name": "简短命名", "feature": "功能卖点", "detail": "设计细节"}


def poster_rank(sample):
    """只用版式信号。白底主体可用于相似商品分析，但不与有排版的海报竞争。"""
    quality = sample.design_quality
    design = sample.library != "subject" and sample.tone != "明亮白底"
    clean = 36 <= sample.span <= 97 and sample.ocr_lines <= 7
    eligible = design and clean and (quality is None or quality >= 0.45)
    title = 1 <= sample.ocr_lines <= 7
    tier = 3 if eligible and title else 2 if eligible else 1 if design and clean else 0
    score = (quality if quality is not None else 0.5) + 0.12 * (sample.copy_source == "图片文字")
    score += 0.06 * (sample.library == "design") - 0.002 * abs(sample.span - 82)
    return tier, round(score, 4)


def poster_candidates(study):
    ranked = sorted(
        range(1, min(len(study.samples), 6) + 1),
        key=lambda i: poster_rank(study.samples[i - 1]),
        reverse=True,
    )
    if not ranked:
        return []
    best, score = poster_rank(study.samples[ranked[0] - 1])
    if best < 2:
        return []
    return [i for i in ranked if poster_rank(study.samples[i - 1]) >= (best, score - 0.18)]


def local_layout(study, subject):
    i, s = max(enumerate(study.samples[:6]), key=lambda pair: poster_rank(pair[1]))
    tall = subject.width / subject.height < 0.75
    food = category_for(study.category) == SNACK
    side = study.layout if study.layout != "center" or not tall else "right"
    return LayoutAdvice(
        reference=i + 1,
        anchor=side,
        height=92 if tall else 84,
        light=next((k for k, v in LIGHTS.items() if v == study.lighting), "neutral"),
        typography="stack" if tall else "line",
        foreground="empty" if food else "pedestal",
        emphasis="detail" if s.ocr_lines else "name",
    )


def analyze_art(
    study, subject, folder, provider=None, progress=None, *, request="", design_library=None
):
    if not study or study.status != "ready" or not study.samples or study.art:
        return
    from app.application.retrieval.design_rag import family_for, knowledge, vision_context

    family = family_for(study.category, food=category_for(study.category) == SNACK)
    box = subject.getbbox()
    ratio = (box[2] - box[0]) / (box[3] - box[1]) if box else subject.width / subject.height
    library = (design_library or knowledge)()
    evidence = library.retrieve(
        family, ratio, study.category + " " + study.lighting, request, with_stage=True
    )
    advice = local_layout(study, subject)
    source = "local"
    attempts = []
    if provider and getattr(provider, "can_analyze_art", False):
        if progress:
            progress(39, "正在用多模态模型分析构图、光色与标题层级")
        try:
            advice = provider.analyze_art(
                subject,
                folder,
                min(6, len(study.samples)),
                eligible=poster_candidates(study),
                context=vision_context(evidence, ratio=ratio, request=request, library=library),
                attempts=attempts,
                progress=progress,
            )
            source = "vision"
        except (StudioError, OSError):
            recovery("reference_fallback")
            source = "fallback"
    apply_art(study, subject, advice, source, attempts=attempts)
    study.art.evidence = evidence


def apply_art(study, subject, advice, source, *, attempts=None):
    if advice.reference > len(study.samples):
        raise StudioError("版式参考编号超出本次入选范围。")
    tall = subject.width / subject.height < 0.75
    if not tall:
        advice = advice.model_copy(update={"anchor": "center", "typography": "line"})
    elif advice.anchor == "center":
        advice = advice.model_copy(update={"anchor": "right"})
    if category_for(study.category) == SNACK:
        advice = advice.model_copy(update={"foreground": "empty"})
    elif advice.foreground == "food":
        advice = advice.model_copy(update={"foreground": "pedestal"})
    candidates = poster_candidates(study)
    corrected = bool(candidates and advice.reference not in candidates and source != "reviewed")
    if corrected:
        advice = advice.model_copy(update={"reference": candidates[0]})
    study.art = ArtStudy(
        source=source,
        advice=advice,
        poster_candidates=candidates,
        corrected=corrected,
        attempts=attempts or [],
    )
    # 保留汇总统计，最终版式另存于 art，避免把设计选择当作样本的原始分布。
    observed = study.composition.split("。")[0]
    if source in {"vision", "reviewed"}:
        study.lighting = LIGHTS[advice.light]
        study.copy_type = COPY_TYPES[advice.emphasis]
    label = {
        "vision": "多模态分析",
        "local": "本地分析",
        "fallback": "视觉服务不可用，已使用本地分析",
        "reviewed": "人工复核",
    }[source]
    if attempts and source == "fallback":
        label = f"视觉分析未完成（{attempts[-1].result}），本地分析"
    elif attempts and len(attempts) > 1 and source == "vision":
        label = f"多模态分析重试成功（复核 {len(attempts[-1].references)} 张），"
    if corrected:
        label += "结合本地版式筛选"
    elif candidates and poster_rank(study.samples[advice.reference - 1])[0] == 3:
        label += "优先从商业海报中"
    position = {"left": "靠左，右侧排字", "center": "居中，上方排字", "right": "靠右，左侧排字"}[
        advice.anchor
    ]
    study.composition = (
        observed + "。" if observed else ""
    ) + f"{label}选用第 {advice.reference} 张作版式参考，商品{position}。"
    study.visual = f"参考光色为{study.lighting}。"
    study.writing = f"参考{study.copy_type}的层级，不沿用参考图原文。"


# 包装识别只采纳完整短句，不把 OCR 中的数字、功效或任意指令写入成图。
TEXTURES = ("粒粒香脆", "酥脆可口", "香酥可口", "颗颗饱满", "香甜酥脆", "香脆可口", "酥松香脆")
OCCASIONS = ("一个都不想放过", "分享好时光", "一起分享", "分享美味")


def package_copy(text, form):
    words = text.split()
    name = next(
        (
            word
            for word in words
            if word
            in {
                p + form
                for p in (
                    "多彩",
                    "混合",
                    "缤纷",
                    "五彩",
                    "原味",
                    "香酥",
                    "香脆",
                    "脆皮",
                    "五香",
                    "盐焗",
                    "奶油",
                    "炭烧",
                    "每日",
                )
            }
        ),
        "",
    )
    claim = next((word for word in TEXTURES if word in words), "")
    line = next((word for word in OCCASIONS if word in words), "")
    return name, claim, line


def recognize_packaging(profile, image, reader):
    """只把独立、完整的食品品名用于检索，防止配料表里的词改变商品品类。"""
    words = reader(image)
    profile._copy_cues = label_cues(words)
    for word in words.split()[:5]:
        form = snack_type(word).form
        if form and (word == form and word == words.split()[0] or package_copy(word, form)[0]):
            profile._packaging = package_copy(words, form)
            profile.name = word
            profile.category = SNACK
            profile.source = "本品包装识别"
            profile.warnings = [w for w in profile.warnings if not w.startswith("未识别")]
            return


def prepare_copy(plan, folder=None, reader=None):
    """只从本品包装提取已核实的短句，其他商品沿用策划文案。"""
    if category_for(plan.profile.category, plan.profile.name) != SNACK:
        return
    name = plan.profile.name
    short = snack_type(name).form or "零食"
    slogan = tagline = ""
    if plan.profile._packaging is not None:
        _, slogan, tagline = plan.profile._packaging
        if slogan or tagline:
            plan.profile.warnings.append("部分文案来自本品包装识别，请核对文字后发布。")
    elif reader and folder:
        from PIL import Image

        with Image.open(folder / "cutout.png") as src:
            words = reader(src)
        observed = snack_type(words).form
        if observed and (observed == short or short == "零食"):
            short = observed
            packaging, slogan, tagline = package_copy(words, short)
            if packaging and (not plan.brief.name or name in (short, "小零食", "坚果炒货" + short)):
                name = packaging
                plan.profile.name = name
                plan.profile.source = "本品包装识别"
            if packaging or slogan:
                plan.profile.warnings.append("部分文案来自本品包装识别，请核对文字后发布。")
    if plan.brief.selling_points:
        slogan = ""
    if name.startswith("坚果炒货") and short != "零食":
        name = short
    if name in ("日常好物", "小零食", "未确认") and short != "零食":
        name = short
    if len(name) > 16:
        name = short
    for shot in plan.shots:
        if not shot.text:
            continue
        if shot.kind == Kind.SCENE and slogan and not plan.brief.selling_points:
            shot.text = Copy(headline=slogan, subtitle="和朋友一起分享")
        elif (
            shot.kind == Kind.FEATURE
            and tagline
            and not plan.brief.selling_points
            and not (plan.marketing and Kind.FEATURE in plan.marketing.evidence)
        ):
            shot.text = Copy(headline=tagline, subtitle="聚会时，记得带一份")
    return name, slogan, tagline


def plan_campaign(plan, evidence, request=""):
    """为竖版零食包装安排三种阅读任务。文案仍走统一的编辑和复核流程。"""
    if (
        not evidence
        or not plan.source
        or not plan.source.food
        or re.search(
            r"极简|简约|无道具|[只仅][要展示保留原]*包装|统一风格|package only",
            request,
            re.IGNORECASE,
        )
    ):
        return
    x, y, right, bottom = plan.source.package
    if not 0.32 <= (right - x) / (bottom - y) <= 0.80:
        return
    name, slogan, tagline = evidence
    snack = snack_type(name)
    form = snack.form
    if not form:
        return
    plan.campaign = "snack"
    items = {s.kind: s for s in plan.shots}
    # 只有经核实的酥脆文案才配咔嚓拟声词。日常场景不引入新的口味、规格或配料。
    crisp = slogan in TEXTURES and "脆" in slogan
    units = form in {"花生", "腰果", "开心果", "瓜子", "糖果", "爆米花", "巴旦木", "坚果"}
    occasion = {
        "膨化食品": "好戏开场，零食就位",
        "饼干糕点": "下午茶，给自己留一份",
        "肉类零食": "出门之前，带上这一口",
        "果干蜜饯": "工位上，留一点小期待",
        "糖果巧克力": "留一份，送给今天的自己",
        "坚果炒货": "抓几颗，解解馋",
    }.get(snack.kind, "留一点时间，吃点喜欢的")
    # 仅让可核对的包装原话和已分割的真实颗粒覆盖营销初稿。
    if slogan:
        items[Kind.SCENE].text = Copy(
            headline="一口咔嚓" + slogan if crisp else slogan,
            subtitle=occasion,
        )
    if (
        not plan.brief.selling_points
        and tagline
        and not (plan.marketing and Kind.FEATURE in plan.marketing.evidence)
    ):
        items[Kind.FEATURE].text = Copy(
            headline=tagline,
            subtitle="你先选，还是我先挑？" if units else "追剧到一半，正好来一口",
        )
    if units and plan.source.particles:
        items[Kind.DETAIL].text = Copy(
            headline="先挑哪一颗？",
            subtitle="袋内实拍 · 局部放大"
            if any(p.status == "detail" for p in plan.source.instances)
            else "包装实拍 · 局部放大",
        )
    if plan.brief.auto_style and not (plan.references and plan.references.status == "ready"):
        from app.application.agents.agent import SCENE_NAMES

        if plan.profile.color in ("暖棕色", "红色", "黄色", "粉色", "橙色"):
            plan.brief.style = Style.WARM
            if plan.brief.mode == "local":
                plan.background = SCENE_NAMES[plan.brief.style] + " · 本地"


def stage_prompt(plan, request):
    from app.application.evaluation.scene_quality import is_food

    lighting = re.findall(
        r"(?:米色|浅蓝色|冷蓝色|乳白色|暖色|灰色)?(?:石台|台面|墙面|石面)|"
        r"(?:左侧|右侧|上方)?(?:有)?(?:竹影|树影|窗影|柔和侧光|漫射光|逆光|顶光)",
        request,
    )
    if plan.production and plan.production.shoot and plan.creative:
        from app.application.design.shoot import stage_brief

        base = stage_brief(plan)
        p = plan.production
        if p.edition >= 11 and p.props and any(t.rim or t.use == "whole" for t in p.takes):
            base += " Keep the entire lower third as a single uninterrupted tabletop for later compositing. No dishes or accessories."
        return base + (" " + "，".join(dict.fromkeys(lighting[:5])) if lighting else "")

    art = plan.references.art if plan.references else None
    a = (
        art.advice
        if art
        else LayoutAdvice(
            reference=1,
            anchor="right",
            height=90,
            light="neutral",
            typography="stack",
            foreground="empty",
            emphasis="name",
        )
    )
    # 用封闭的材质、光色和方向词表重建空景，不透传商品名、营销文字或模型自由描述。
    food = is_food(plan, request)
    base = {
        "warm": "warm honey amber wall with a satin tabletop and golden side light"
        if food
        else "warm sand beige wall, soft sunlight and an ivory tabletop",
        "cool": "cool ice blue seamless wall, pale blue tabletop, soft diffused side light",
        "garden": "light cream tabletop with soft sage shadows and dappled sunlight",
    }[plan.brief.style.value]
    materials = {
        "木": "natural wooden",
        "大理石": "subtly veined marble",
        "玻璃": "glossy glass",
        "石板": "matte slate",
        "陶瓷": "smooth ceramic",
    }
    material = next((v for k, v in materials.items() if k in request), "")
    if material:
        base += f", {material} surface"
    if "逆光" in request:
        base += ", bright backlight"
    frame = plan.creative.story.scene if plan.creative else None
    if frame and frame.stage:
        from app.application.design.scenery import describe

        base = describe(frame.stage)
        if "逆光" in request:
            base += ", bright backlight"
    elif frame:
        base += (
            ", "
            + {
                "prism": "cool rim light and pale blue reflections",
                "silk": "soft blush gradients with flowing reflected light",
                "linen": "warm diffused window light with subtle linen texture",
                "botanical": "dappled daylight with gentle sage reflections",
                "comic": "golden light and vivid teal reflected light",
                "sunlit": "soft angled sunlight",
            }[frame.setting]
        )
        if frame.light_axis:
            base += (
                ", "
                + {
                    "diagonal": "angled bands of light",
                    "halo": "soft circular illumination",
                    "window": "diffuse window reflections",
                }[frame.light_axis]
            )
    if (
        plan.production
        and plan.production.edition >= 7
        and food
        and plan.production.props
        and plan.brief.auto_style
        and plan.brief.style == Style.WARM
        and not material
        and not lighting
    ):
        base = (
            "seamless warm cream and apricot studio wall with a matte honey tabletop, "
            "strong upper-left late afternoon sunlight, soft angled window shadows, "
            "low viewing angle. Surface begins 72 percent down the frame, "
            "single continuous surface without steps or podiums"
        )
    if lighting:
        base += ". " + "，".join(dict.fromkeys(lighting[:5]))
    empty_corner = {"left": "top right", "right": "top left", "center": "top center"}[
        frame.anchor if frame else a.anchor
    ]
    from app.application.prompts.registry import prompt

    return prompt("stage", base=base + ", 70 mm lens", corner=empty_corner)
