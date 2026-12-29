"""从实拍比例、文案、品牌色和素材数量生成可重放的版面几何。"""

from app.application.design.freeform import solve_free
from app.application.design.spread import NAMES as SPREADS
from app.application.design.spread import solve
from app.application.design.tabletop import compose_shot
from app.domain.design.art import Composition
from app.domain.design.models import Kind

NAMES = {
    **SPREADS,
    "marquee": "撞色大字",
    "concert": "聚光剧场",
    "cover": "弧面画报",
    "gallery": "拱窗特写",
    "diptych": "双景特写",
    "panorama": "横幅图鉴",
}


def arrange(plan, shot, frame, index, subject):
    p = plan.production
    if p.edition >= 10:
        planner = (
            compose_shot
            if p.edition >= 11 and p.props and shot.kind not in p.omit_props
            else solve_free
        )
        concept = planner(plan, shot, frame, index, subject)
        if concept:
            return concept
    if p.edition >= 9:
        concept = solve(plan, shot, frame, index, subject)
        if concept:
            return concept
    if (
        p.edition < 8
        or not p.takes
        or p.unified
        or p.mood == "quiet"
        or not shot.text
        or shot.kind not in (Kind.FEATURE, Kind.DETAIL)
    ):
        return None
    feature = shot.kind == Kind.FEATURE
    ratio = subject.width / subject.height
    # 同款实拍优先，画质相似时优先使用上张未展示的取景。
    used = {idx for k, c in plan.checks.items() if k != shot.kind for idx in c.take_ids}
    macros = sorted(
        [i for i, t in enumerate(p.takes) if t.use == "macro"],
        key=lambda i: (p.takes[i].source == "detail", i not in used, p.takes[i].quality),
        reverse=True,
    )
    if not macros and not feature:
        return None
    n = len(shot.text.headline)
    snack = plan.creative.story.family == "snack"
    theme = frame.stage.palette if frame.stage else ("citrus" if feature else "jade")
    if snack and p.mood == "auto":
        theme = (("citrus", "amber", "rose") if feature else ("jade", "oat", "jade"))[index]
    layout = (("marquee", "concert", "cover") if feature else ("diptych", "gallery", "panorama"))[
        index
    ]
    if layout == "diptych" and len(macros) < 2:
        layout = "cover"
    anchor = p.locked_anchor or frame.anchor
    if not p.locked_anchor and not feature and index == 0:
        # 细节页优先给特写留出与卖点页不同的阅读起点。
        prev = p.candidates.get(Kind.FEATURE, [])
        if prev:
            anchor = "right" if prev[0].anchor == "left" else "left"
    if not p.locked_anchor:
        if (feature and index == 1) or ratio > 1.13:
            anchor = "center"
        elif anchor == "center":
            anchor = "right" if index == 2 else "left"
    if anchor == "center":
        if not feature:
            # 横向实物在上方，实拍窗并列置于底部。
            layout = "panorama"
            views = macros[:2]
            w = min(650, round(350 * ratio) + 300)
            windows = (
                [(800 - w - 20, 1165, 780, 1505), (820, 1165, 820 + w, 1505)]
                if len(views) > 1
                else [(370, 1165, 1230, 1505)]
            )
            product = (74, 337, 1526, 1000)
            cap = (412, 237, 1188, 303)
            heading = (132, 48, 1468, 205)
            if index == 1:
                # 先读图再读商品。下方实物单独落台，标题与近照并排。
                heading = (74, 126, 800, 433)
                cap = (74, 492, 800, 573)
                product = (82, 645, 1518, 1365)
                windows = [(876, 108, 1492, 563)]
                views = macros[:1]
            elif index == 2:
                product = (80, 90, 1520, 841)
                heading = (82, 1055, 800, 1285)
                cap = (93, 1377, 760, 1465)
                windows = [(900, 1050, 1478, 1460)]
                views = macros[:1]
        else:
            layout = "concert"
            views, windows = [], []
            heading = (92, 56, 1508, 280 if n < 10 else 310)
            cap = (354, 345, 1246, 424)
            product = (60, 477, 1540, 1392)
            if index == 0:
                product = (60, 348, 1540, 1190)
                cap = (335, 1440, 1265, 1521)
            elif index == 2:
                heading = (95, 80, 967, 358)
                cap = (1054, 164, 1494, 275)
                product = (60, 422, 1540, 1388)
    else:
        # 先定实物列的占比，再由标题长度、素材数量与剩余宽度决定实拍窗口。
        span = round(min(894, max(610, 1325 * ratio + (frame.split or 52) * 2 - 64)))
        if n > 10:
            span -= 59
        if p.repairs.get(shot.kind) == "crowded":
            span -= 50
        edge = 68 + span
        x, r = edge + 48, 1520
        product = (58, 68, edge, 1390)
        windows = []
        views = []
        if layout == "concert":
            layout = "cover"
        if layout == "marquee":
            heading = (x, 294, r, 871)
            cap = (x + 18, 1045, r - 18, 1147)
        elif layout == "cover":
            heading = (x, 151, r, 585)
            cap = (x + 12, 667, r - 12, 749)
            if macros:
                views = macros[:1]
                windows = [(x + 20, 899, r - 20, 1330)]
        elif layout == "diptych":
            heading = (x, 112, r, 315 if n < 8 else 384)
            cap = (x, heading[3] + 38, r, heading[3] + 115)
            start = cap[3] + 84
            mid = (start + 1406) // 2
            windows = [(x + 14, start, r - 60, mid - 41), (x + 60, mid + 41, r - 14, 1406)]
            views = macros[:2]
        elif layout == "gallery":
            heading = (x, 139, r, 377)
            cap = (x, 417, r, 491)
            windows = [(x + 20, 593, r - 20, 1354)]
            views = macros[:1]
        else:
            heading = (112, 58, 1488, 249)
            cap = (342, 303, 1258, 389)
            product = (60, 451, edge, 1392)
            views = macros[:2]
            if len(views) == 2:
                windows = [(x + 5, 514, r - 55, 900), (x + 55, 979, r - 5, 1365)]
            else:
                windows = [(x + 8, 536, r - 8, 1340)]
        if anchor == "right":

            def flip(rect):
                l, t, u, b = rect
                return 1600 - u, t, 1600 - l, b

            product, heading, cap = map(flip, (product, heading, cap))
            windows = list(map(flip, windows))
    frame.anchor = anchor
    if feature:
        frame.typeface = "bold"
    else:
        frame.focus = "detail"
    angle = (4 if anchor == "left" else -4) if layout == "marquee" and ratio < 0.86 else 0
    return Composition(
        layout=layout,
        palette=theme,
        product=product,
        heading=heading,
        caption=cap,
        angle=angle,
        indices=views,
        windows=windows,
    )
