"""用真实尺寸搜索可用版面。候选持久化为几何，改字不重新生成位置。"""

from math import cos, radians, sin

from app.domain.design.art import Composition
from app.domain.design.models import SIZE, Kind

NAMES = {
    "daylight": "日光静物",
    "broadside": "斜切招贴",
    "herbarium": "花叶图鉴",
    "editorial": "杂志特写",
}


def windows(region, count, flow):
    """横竖顺序由可用空间确定，保留相框和阴影的安全距离。"""
    if count == 0:
        return []
    x, y, r, b = region
    across = r - x > b - y
    available = ((r - x) if across else (b - y)) - 72 * (count - 1)
    cross = (b - y) if across else (r - x)
    span = available // count
    if min(span, cross) < 154:
        return []
    result = []
    for i in range(count):
        extent = min(cross, round(span * (1.13 if flow == "orbit" else 1.54)))
        offset = (
            (cross - extent) // 2 if count == 1 or flow == "column" else (cross - extent) * (i % 2)
        )
        u = (span + 72) * i
        left, top, w, h = (u, offset, span, extent) if across else (offset, u, extent, span)
        result.append((x + left, y + top, x + left + w, y + top + h))
    return result


def solve(plan, shot, frame, index, subject):
    """遍历分栏、标题行数与主体角度，兼顾字级、实物跨度和细节清晰度。"""
    p, story = plan.production, plan.creative.story
    k = shot.kind
    if p.unified or p.mood == "quiet" or not shot.text or not p.takes or k == Kind.WHITE:
        return None
    snack = story.family == "snack"
    detail = k == Kind.DETAIL
    feature = k == Kind.FEATURE
    scene = k == Kind.SCENE
    # 摄影主景保留一条旧版拍摄路径作为独立构图备选。
    if scene and index == 2 and story.prop not in ("plate", "boat"):
        return None
    palette = frame.stage.palette if frame.stage else "oat"
    if snack and p.mood == "auto" and plan.creative.source != "vision":
        palette = "jade" if detail else "citrus" if feature else palette
    layout = (
        "daylight"
        if scene
        else "broadside"
        if feature
        else "herbarium"
        if palette == "jade"
        else "editorial"
    )
    ratio = subject.width / subject.height
    if not 0.16 <= ratio <= 4:
        return None
    original = getattr(story, k)
    flow = original.flow or ("orbit" if detail else "diagonal" if feature else "column")
    prop = story.prop if p.props and k not in p.omit_props else "none"
    available = [i for i, t in enumerate(p.takes) if t.use == "whole"]
    serving = "none"
    if available and prop in ("plate", "boat") and plan.source.food and (scene or feature):
        serving = prop if scene or p.fixed_dish else ("boat" if prop == "plate" else "plate")
    if index == 1:
        flow = "band" if flow != "band" and serving == "none" else "diagonal"
    elif index == 2:
        flow = "column" if flow != "column" else "orbit"
    anchor = p.locked_anchor or original.anchor
    if not p.locked_anchor:
        if ratio > 1.07 or flow == "band":
            anchor = "center"
        elif anchor == "center" and (index or plan.creative.source != "vision"):
            anchor = "right" if scene else "left"
        elif index == 2:
            anchor = "left" if anchor == "right" else "right"
    if anchor == "center" and serving != "none":
        if not p.locked_anchor:
            anchor = "right" if scene else "left"
        else:
            serving = "none"
    if anchor == "center":
        flow = "band"
    elif flow == "band":
        flow = "column"
    used = {i for role, check in plan.checks.items() if role != k for i in check.take_ids}
    macros = sorted(
        (i for i, t in enumerate(p.takes) if t.use == "macro"),
        key=lambda i: (p.takes[i].source == "detail" and detail, i not in used, p.takes[i].quality),
        reverse=True,
    )
    if (
        feature
        and index == 0
        and (prints := [i for i, t in enumerate(p.takes) if t.use == "print"])
    ):
        macros = prints
    if detail and not macros:
        return None
    if (
        serving != "none"
        or (scene and not plan.source.food)
        or (not detail and (not p.props or k in p.omit_props))
    ):
        macros = []
    if scene and not any(t.status == "detail" for t in plan.source.instances):
        macros = []
    count = min(len(macros), (3 if flow == "orbit" else 2) if detail else 1)
    if flow == "band" and not detail:
        count = 0
    if index == 2 and detail:
        count = min(1, count)
    footer = detail and anchor != "center" and bool(shot.text.subtitle)
    title = shot.text.headline
    target = (frame.scale or 85) * 16
    if p.repairs.get(k) == "sparse":
        target = 1490
    best = None
    for lines in (1, 2):
        if lines == 2 and len(title) < 4:
            continue
        for pct in range(41, 64, 2):
            for tilt in (
                (3, 5, 7) if feature and anchor != "center" and flow == "diagonal" else (0,)
            ):
                theta = radians(tilt)
                slope = (ratio * cos(theta) + sin(theta)) / (cos(theta) + ratio * sin(theta))
                width = round(pct * 16)
                tray = None
                if anchor == "center":
                    # 标题带、实拍窗与商品按可用高度分配，优先保证横向商品宽度。
                    band = round(145 + (pct - 41) * 5)
                    heading = (90, 54, 1510, 54 + band)
                    cap = (198, band + 125, 1402, band + 196)
                    floor = 1490 if not count else 1062
                    product = (70, cap[3] + 48, 1530, floor)
                    area = (135, floor + 82, 1465, 1510)
                else:
                    foot = 1350 if footer else 1446 + round((pct - 51) * 2)
                    product = (60, 72, 60 + width, foot)
                    x, r = width + 104, 1522
                    if r - x < 460:
                        continue
                    em = min((r - x) / max(1, (len(title) + lines - 1) // lines), 188)
                    title_h = round(min(490, em * lines * 1.14))
                    if title_h < 72:
                        continue
                    y = (135 if detail else 162 if feature else 280) + round((frame.lift or 0) * 9)
                    if not count and serving == "none":
                        y += 133
                    heading = (x, y, r, y + title_h)
                    cap = (
                        (145, 1430, 1455, 1522)
                        if footer
                        else (x, y + title_h + 77, r, y + title_h + 166)
                    )
                    top = heading[3] + 95 if footer else cap[3] + 85
                    area = (x + 30, top, r - 23, foot - 8)
                    if serving != "none":
                        tray = (x - 7, max(top, foot - round((r - x) * 0.78)), r + 10, foot)
                        if tray[3] - tray[1] < 355:
                            continue
                boxes = windows(area, count, flow)
                if count and len(boxes) != count:
                    continue
                w = product[2] - product[0]
                h = product[3] - product[1]
                ph = min(h, w / slope)
                pw = ph * slope
                if max(pw, ph) < 810 or min(ph, pw) < 140:
                    continue
                font = min(
                    (heading[2] - heading[0]) / max(1, (len(title) + lines - 1) // lines),
                    (heading[3] - heading[1]) / lines,
                )
                if font < 42:
                    continue
                # 比较实际可填满的面积而非空框面积。限制糊片在成图中放大的收益。
                real = 0
                for i, (l, t, r, b) in zip(macros[:count], boxes, strict=True):
                    a, d, e, f = p.takes[i].box
                    real += min(r - l, 2.85 * (e - a)) * min(b - t, 2.85 * (f - d))
                utility = (
                    min(1, font / (121 if detail else 161)) * 27
                    + min(1, max(pw, ph) / target) * 33
                    + 11 * pw * ph / 1e6
                    + min(1, real / 350000) * 14
                    - abs(pct - (frame.split or 50)) * 0.27
                    - (4 if detail and lines > 1 else 0)
                    - abs(tilt - 5) * 0.56
                )
                if best is None or utility > best[0]:
                    best = (utility, product, heading, cap, boxes, tray, tilt, lines)
    if best is None:
        return None
    _, product, heading, cap, boxes, tray, tilt, lines = best
    if anchor == "right":

        def flip(rect):
            x, y, r, b = rect
            return SIZE - r, y, SIZE - x, b

        product, heading, cap = map(flip, (product, heading, cap))
        boxes = list(map(flip, boxes))
        tray = flip(tray) if tray else None
        tilt = -tilt
    frame.anchor = anchor
    if detail:
        frame.focus = "detail"
    if feature:
        frame.typeface = "bold"
    return Composition(
        layout=layout,
        palette=palette,
        flow=flow,
        serving=serving,
        tray=tray,
        product=product,
        heading=heading,
        caption=cap,
        windows=boxes,
        indices=macros[:count],
        angle=tilt,
        lines=lines,
        footer=footer,
    )
