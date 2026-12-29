"""每张图生成独立的实拍、平面和编辑方向。逐版渲染，内存仅保留领先者和当前版。"""

from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from app.domain.design.models import SIZE, Kind, StudioError
from app.infrastructure.composition.stage import COLORS
from app.infrastructure.rendering.layout import UnsafeLayout

NAMES = {
    "scene": ("摄影棚侧光", "分层光影", "杂志留白"),
    "feature": ("撞色招贴", "立体纸艺", "斜切画报"),
    "detail": ("细节图鉴", "光环特写", "纹理画册"),
}


def concepts(plan, kind, subject):
    preferred = getattr(plan.creative.story, kind)
    p = plan.production
    stage = preferred.stage
    for index in range(3):
        frame = preferred.model_copy(deep=True)
        if index == 0:
            if (
                not p.unified
                and plan.campaign
                and kind != Kind.SCENE
                and (p.edition < 6 or (p.mood != "quiet" and plan.creative.source != "vision"))
            ):
                frame.setting = "comic" if kind == Kind.FEATURE else "botanical"
                frame.stage = None
            # 第一个候选保留已验证的视觉参数，其余候选再探索变体。
            if (
                p.edition < 9
                or plan.creative.source != "vision"
                or kind in plan.creative.story.recovered_roles
            ):
                frame.scale = max(frame.scale or 86, 90)
                if frame.anchor != "center":
                    frame.split = max(51, frame.split or 52)
                frame.lift = 4 if kind == Kind.SCENE else 2
        elif index == 1:
            if stage and not p.unified:
                mode = {"scene": "arch", "feature": "folds", "detail": "orbit"}[kind]
                frame.stage = stage.model_copy(
                    update={
                        "pattern": mode if mode != stage.pattern else "wave",
                        "angle": -stage.angle,
                        "horizon": 76,
                        "layers": 4,
                    }
                )
            frame.light_axis = "halo"
            frame.lift = 0
        else:
            if not p.unified and stage:
                frame.stage = stage.model_copy(
                    update={
                        "pattern": "terrace" if stage.pattern != "terrace" else "lattice",
                        "angle": -28,
                        "surface": "paper",
                        "layers": 3,
                        "horizon": 63,
                    }
                )
            if kind != Kind.SCENE and frame.anchor != "center" and not p.unified:
                frame.anchor = "left" if frame.anchor == "right" else "right"
            frame.lift = -1
            frame.split = max(45, (frame.split or 52) - 4)
            frame.light_axis = "diagonal"
        if subject.width > 1.36 * subject.height and kind == Kind.FEATURE and index == 1:
            frame.anchor = "center"
        issue = p.repairs.get(kind)
        if issue == "sparse":
            frame.scale, frame.split = 94, 62
            if subject.width >= subject.height and kind != Kind.SCENE:
                frame.anchor = "center"
        elif issue == "crowded":
            frame.scale, frame.split, frame.lift = 82, 47, 1
        elif issue == "echo" and not p.locked_anchor and not p.unified:
            frame.anchor = "right" if frame.anchor == "left" else "left"
            frame.lift = -4
        elif issue == "weak_type":
            frame.typeface = "bold"
        yield index, frame


def align_table(image, anchor):
    """台面有两道清晰边缘时，把包装落脚点对准可见上表面，避免悬在立面上。"""
    cx = {"left": 28, "center": 50, "right": 72}[anchor]
    field = np.asarray(image.convert("L").resize((100, 100)), dtype=np.float32)
    column = np.median(field[:, cx - 15 : cx + 15], axis=1)
    delta = np.diff(column)
    front = int(np.argmin(delta[73:92])) + 74
    back = int(np.argmax(delta[58 : front - 5])) + 59
    if delta[front - 1] > -22 or delta[back - 1] < 14 or front - back > 22:
        return image
    # 保留顶部与光位，等比收紧构图。仅在 15% 以内微调。
    side = round(image.width * min(1, max(0.85, (front + back) / 184)))
    left = round((image.width - side) * cx / 100)
    return image.crop((left, 0, left + side, side)).resize(image.size, Image.Resampling.LANCZOS)


def photo_stage(folder, plan, frame):
    raw = (folder / "background.png").read_bytes()
    if sha256(raw).hexdigest() != plan.production.verified_sha256:
        raise StudioError("摄影背景与已复核底片不一致，请重新生成。")
    with Image.open(BytesIO(raw)) as src:
        bg = ImageOps.fit(src.convert("RGB"), (SIZE, SIZE), method=Image.Resampling.LANCZOS)
    # 只在排字区叠柔光，保留墙面、台面颗粒、自然阴影和渐变。
    return veil(align_table(bg, frame.anchor), frame, 0.64)


def veil(bg, frame, strength):
    v, u = np.mgrid[0:1:200j, 0:1:200j].astype(np.float32)
    if frame.anchor == "left":
        u = 1 - u
    if frame.anchor == "center":
        falloff = (v - 0.11) / 0.21
    else:
        falloff = np.maximum((u - 0.38) / 0.24, (v - 0.41) / 0.25)
    mask = Image.fromarray(np.uint8(255 * strength * (1 - falloff.clip(0, 1)))).resize(
        bg.size, Image.Resampling.BICUBIC
    )
    bg.paste("#fffaf1", (0, 0, *bg.size), mask)
    return bg


def printed_stage(bg, frame):
    if not frame.stage:
        return bg
    light, _, ink, accent, _ = COLORS[frame.stage.palette]
    draw = ImageDraw.Draw(bg)
    edge = -1 if frame.anchor == "left" else 1
    for offset, color in [(-15, accent), (0, ink)]:
        y0, y1 = 1060 + edge * 152 + offset, 1060 - edge * 152 + offset
        draw.polygon([(0, y0), (SIZE, y1), (SIZE, SIZE), (0, SIZE)], color)
    for i in range(4):
        draw.line((0, y0 + 380 + i * 12, SIZE, y1 + 380 + i * 12), light, width=2)
    return bg


def quietness(bg, rect):
    # 先量背景，再加字。按实际标题安全框统计细碎纹理干扰。
    field = np.asarray(bg.crop(rect).convert("L").resize((104, 54)), dtype=np.float32)
    gy, gx = np.gradient(field)
    return float(1 - min(1, np.mean(np.hypot(gx, gy)) / 12))


def rank(plan, kind, row, frame, features):
    p = plan.production
    quiet = features.get("quiet", 1)
    # 量真实排版后的字面大小，不把标题框当成字形。
    hierarchy = min(1, features.get("title_area", 1) / 0.108) ** 0.5 * min(
        1, features.get("title_height", 180) / 130
    )
    others = [rows[0] for k, rows in p.candidates.items() if k != kind and rows]
    repeats = [
        r
        for r in others
        if (r.stage.pattern if r.stage else r.setting)
        == (frame.stage.pattern if frame.stage else frame.setting)
    ]
    target = {"scene": "studio", "feature": "graphic", "detail": "editorial"}[kind]
    # 不按候选编号加分，衡量成图是否符合本张用途及用户偏好。
    stage = frame.stage
    fit = {
        "studio": 1.0
        if row.photo
        else 0.63
        if stage and stage.surface in ("stone", "oak", "glass", "satin")
        else 0.46,
        "graphic": 0.5 * float(frame.typeface == "bold")
        + 0.5
        * float(
            frame.setting == "comic"
            and not stage
            or stage is not None
            and stage.pattern in ("folds", "rays")
        ),
        "editorial": 0.45 * float(frame.focus == "detail")
        + 0.3 * quiet
        + 0.25 * float(frame.typeface == "serif" or frame.setting == "botanical" and not stage),
    }
    intent = 1.0 if p.unified else 0.78 * fit[target] + 0.22 * fit.get(p.strategy, fit[target])
    row.metrics.update(
        quiet=round(quiet, 3),
        variety=1.0 if not repeats or p.unified else 0.15,
        intent=round(intent, 3),
        hierarchy=round(hierarchy, 3),
    )
    row.score = round(
        0.61 * row.score + 9 * quiet + 7 * row.metrics["variety"] + 12 * intent + 11 * hierarchy, 2
    )
    row.frame = frame
    row.title = (
        NAMES[kind][row.variant] if not p.unified else ("统一主版", "轻光版", "紧凑版")[row.variant]
    )


def sequence_fit(row, concept, plan, kind, check):
    """比较实际画面几何、色板及取景，避免靠更换分镜名称伪造差异。"""
    prior = [
        group[0].treatment.composition
        for k, group in plan.production.candidates.items()
        if k != kind and group and group[0].treatment and group[0].treatment.composition
    ]

    def distance(old):
        def shift(a, b):
            return min(1, sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 1400)

        return (
            0.23 * shift(old.product, concept.product)
            + 0.24 * shift(old.heading, concept.heading)
            + 0.19 * (old.palette != concept.palette)
            + 0.12 * (old.serving != concept.serving)
            + 0.12 * (old.indices != concept.indices)
            + 0.10 * min(1, abs(old.angle - concept.angle) / 5)
        )

    if prior:
        variety = min(distance(other) for other in prior)
        row.metrics["sequence_distance"] = round(variety, 3)
        row.score -= max(0, 0.48 - variety) * 18
    if (
        kind != Kind.DETAIL
        and plan.source.food
        and kind not in plan.production.omit_props
        and (any(t.rim or t.use == "whole" for t in plan.production.takes))
    ):
        # 仅实际可见且已经核对的实物计分。保留无器皿的备选方案。
        served = bool(concept.tray and check.particles and not concept.indices)
        row.metrics["served"] = float(served)
        row.score = 0.94 * row.score + 6 * served
    row.score = round(row.score, 2)


def select_concept(
    folder, plan, shot, original, subject, compose, evaluate, judge=None, *, standard=False
):
    from app.application.design.art_direction import treatment
    from app.application.design.compositions import NAMES as FORMATS
    from app.application.design.compositions import arrange
    from app.infrastructure.rendering.aesthetic import AD_MODEL, MODEL, grade
    from app.infrastructure.rendering.commercial import LABELS

    k = shot.kind
    p = plan.production
    previous = plan.creative.options.get(k)
    # 无副标题的自由构图会把副标题框高度置零。用户后来加字时，单独重排这一张。
    if previous and shot.text and shot.text.subtitle:
        art = previous[0].treatment
        if art and art.composition:
            left, top, right, bottom = art.composition.caption
            if right <= left or bottom <= top:
                plan.creative.options.pop(k)
                p.candidates.pop(k, None)
                previous = None
    # 其他改字及复核修复只重放已选分镜。主动重排时清空当前候选。
    if previous and previous[0].frame:
        winner = previous[0]
        features = {}
        canvas, check = compose(
            folder,
            plan,
            shot,
            original,
            subject,
            winner.frame,
            winner.variant,
            photo=winner.photo,
            treatment=winner.treatment,
            studio=True,
            features=features,
        )
        if winner.treatment and winner.treatment.finish == "vault":
            measured = evaluate(
                canvas, check, winner.frame, winner.variant, getattr(plan.creative.story, k)
            )
            rank(plan, k, measured, winner.frame, features)
            winner.metrics = measured.metrics
            winner.layout_score = winner.score = measured.score
            winner.font_name = features.get("font_name", "")
            title = features.get("title_height", 0)
            sub = features.get("caption_height", 0)
            if title:
                winner.metrics.update(
                    title_px=title,
                    caption_px=sub,
                    reading=min(1, title / 100, sub / 42 if sub else 1),
                )
        plan.checks[k] = check
        return canvas
    preferred = getattr(plan.creative.story, k)
    rows = []
    best = None
    failures = 0
    scoring = judge is not None and p.edition >= 6
    ad = scoring and p.edition >= 7 and hasattr(judge, "predict_pair")
    # 按已经输出的图片比较实际边缘分布，重排时排除自身和白底，杜绝过期文件影响结果。
    from app.application.evaluation.campaign import structure

    grids = []
    if p.edition >= 13 and not p.unified:
        for role in (Kind.SCENE, Kind.FEATURE, Kind.DETAIL):
            path = folder / f"{role}.jpg"
            if role != k and role in plan.checks and path.is_file():
                with Image.open(path) as prior:
                    grids.append(structure(prior))
    for index, frame in concepts(plan, k, subject):
        if p.locked_palette:
            frame.stage = (frame.stage or preferred.stage).model_copy(
                update={"palette": p.locked_palette}
            )
        concept = None if standard else arrange(plan, shot, frame, index, subject)
        if p.locked_palette and concept:
            concept.palette = p.locked_palette
        if p.edition >= 8 and p.locked_anchor:
            frame.anchor = p.locked_anchor
        art = treatment(plan, shot, frame, index) if p.edition >= 6 else None
        if concept and art:
            art.composition = concept
            if p.title_face == "auto" and not p.repairs.get(k):
                art.face = (
                    "heavy"
                    if k == Kind.SCENE
                    else (
                        "heavy"
                        if k == Kind.FEATURE
                        else "brush"
                        if concept.palette == "jade"
                        else "display"
                    )
                )
        photo = (
            k == Kind.SCENE
            and p.background == "photo"
            and (
                index == 0
                or bool(index == 1 and concept and concept.free and concept.scenery != "arcade")
            )
        )
        if art and concept:
            from app.infrastructure.rendering.editorial import art_finish

            art_finish(plan, shot, art, index, photo)
        try:
            features = {}
            canvas, check = compose(
                folder,
                plan,
                shot,
                original,
                subject,
                frame,
                index,
                photo=photo,
                studio=True,
                features=features,
                treatment=art,
            )
        except UnsafeLayout:
            failures += 1
            continue
        row = evaluate(canvas, check, frame, index, preferred)
        row.photo = photo
        row.sampled_light = (
            k == Kind.SCENE and p.background != "local" and not photo and not concept
        )
        rank(plan, k, row, frame, features)
        if (
            p.edition >= 10
            and k in (Kind.FEATURE, Kind.DETAIL)
            and p.props
            and k not in p.omit_props
        ):
            views = {t.source for t in p.takes if t.use == "view"}
            if views:
                target = "side" if k == Kind.FEATURE else "back"
                selected = {p.takes[i].source for i in check.take_ids}
                fit = 1.0 if target in selected else 0.65 if views & selected else 0
                row.metrics["view_match"] = fit
                row.score = round(0.82 * row.score + 18 * fit, 2)
        if concept and concept.flow and preferred.flow:
            match = float(concept.flow == preferred.flow)
            row.metrics["flow_match"] = match
            row.score = round(0.95 * row.score + 5 * match, 2)
        if concept and k == Kind.DETAIL:
            # 细节图评估不同来源的有效取景，避免单张放大过多或只重复主海报视角。
            total = min(
                3 if concept.flow and p.edition >= 9 else 2,
                sum(t.use in ("macro", "view") for t in p.takes),
            )
            coverage = len(set(concept.indices)) / max(1, total)
            row.metrics["source_variety"] = coverage
            row.score = round(0.87 * row.score + 13 * coverage, 2)
        if art:
            if p.edition >= 11 and concept and p.props and not p.unified:
                sequence_fit(row, concept, plan, k, check)
            row.treatment = art
            row.title = FORMATS[concept.layout] if concept else LABELS[art.material]
            if concept and concept.free:
                row.title = "轮廓构图 · " + row.title
                if concept.rim_ids or concept.tray and concept.scenery:
                    row.title += " · " + ("纸托" if concept.serving == "boat" else "釉陶碗")
                elif concept.scenery == "arcade":
                    row.title += " · 光廊"
                elif concept.scenery == "folio":
                    row.title += " · 版画"
                if k == Kind.SCENE and index == 1:
                    row.title += " · 高标题"
            if concept and concept.flow:
                row.title += (
                    " · "
                    + {"band": "通栏", "orbit": "错落", "column": "侧排", "diagonal": "对角"}[
                        concept.flow
                    ]
                )
            if art.finish != "classic":
                from app.infrastructure.rendering.editorial import NAMES as FINISH

                row.title = (
                    ("实景底片" if photo else FINISH[art.finish])
                    + " · "
                    + {"band": "通栏", "column": "侧排", "orbit": "错落", "diagonal": "对角"}.get(
                        concept.flow, "画幅"
                    )
                )
            if features.get("caption_height") and features.get("title_height"):
                title, sub = features["title_height"], features["caption_height"]
                scale = min(1, sub / 42, title / 100, title / (1.85 * sub))
                row.metrics.update(
                    title_px=round(title, 1), caption_px=round(sub, 1), reading=round(scale, 3)
                )
                row.score = round(0.89 * row.score + 11 * scale, 2)
            if grids:
                candidate_grid = structure(canvas)
                similarity = max(float(candidate_grid @ previous) for previous in grids)
                row.metrics["pattern_overlap"] = round(similarity, 3)
                row.score -= min(18, max(0, similarity - 0.22) * 32)
            if p.edition >= 13 and not p.unified:
                previous_looks = [
                    v[0].treatment
                    for role, v in p.candidates.items()
                    if role != k and v and v[0].treatment
                ]
                if art.finish != "classic" and any(a.finish == art.finish for a in previous_looks):
                    row.score -= 4
                if p.repairs.get(k) == "echo":
                    row.score -= 12 * (1 - row.metrics.get("sequence_distance", 0.5))
            row.font_name = features.get("font_name", "")
            if ad:
                prediction, ad_score = judge.predict_pair(canvas)
            else:
                prediction = judge.predict(canvas) if scoring else None
                ad_score = None
            scoring = prediction is not None
            ad = scoring and ad_score is not None
            grade(row, prediction, ad_score)
            if p.edition >= 13 and ad and row.ad_score is not None:
                row.score = round(0.76 * row.score + 0.24 * 25 * (row.ad_score - 1), 2)
        rows.append(row)
        if not best or row.score > best[0].score:
            if best:
                best[1].close()
            best = row, canvas, check
        else:
            canvas.close()
    p.rejected[k] = p.rejected.get(k, 0) + failures
    if not best:
        if (
            not standard
            and p.edition >= 8
            and p.takes
            and (k in (Kind.FEATURE, Kind.DETAIL) or p.edition >= 9)
        ):
            # 实拍不足或广告排字未通过时，让旧排版器重排。保留本轮的实拍清单。
            return select_concept(
                folder, plan, shot, original, subject, compose, evaluate, judge, standard=True
            )
        if k not in p.repairs:
            p.repairs[k] = "weak_type"
            return select_concept(
                folder, plan, shot, original, subject, compose, evaluate, judge, standard=standard
            )
        raise UnsafeLayout("重排后仍无通过像素与文字检查的版式。")
    if scoring:
        p.judge = MODEL
    if ad:
        p.ad_judge = AD_MODEL
    if (not scoring and any(r.aesthetic is not None for r in rows)) or (
        not ad and any(r.ad_score is not None for r in rows)
    ):
        # 中途丢失模型时恢复同组原始分，必要时重放，不混用两种分数。
        for r in rows:
            grade(r, r.aesthetic if scoring else None)
        winner = max(rows, key=lambda r: r.score)
        if winner is not best[0]:
            best[1].close()
            best = (
                winner,
                *compose(
                    folder,
                    plan,
                    shot,
                    original,
                    subject,
                    winner.frame,
                    winner.variant,
                    photo=winner.photo,
                    studio=True,
                    treatment=winner.treatment,
                ),
            )
    p.candidates[k] = sorted(rows, key=lambda r: -r.score)
    plan.creative.options[k] = p.candidates[k][:2]
    plan.checks[k] = best[2]
    best[2].attempts = 1 + int(k in p.repairs)
    if k == Kind.SCENE:
        if best[0].photo:
            plan.background = "已复核模型空景 · 原图实物合成"
        elif p.background != "local":
            plan.background = "模型空景光色 · 原图实物合成"
    return best[1]
