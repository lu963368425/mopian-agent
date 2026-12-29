"""把实拍资格和安全边距纳入构图。只在有可见实物时预留器皿，旧版作品保持原样。"""

from math import cos, radians, sin

from app.application.design.freeform import solve_free
from app.domain.design.art import Composition
from app.domain.design.models import SIZE, Kind


def rim_indices(takes, limit=2):
    chosen = []
    for i, t in enumerate(takes):
        if not t.rim or t.source != "cutout" or t.use != "macro":
            continue
        if any(t.rim.digest == takes[j].rim.digest for j in chosen):
            continue
        chosen.append(i)
        if len(chosen) == limit:
            break
    return chosen


def still_life(plan, shot, frame, subject):
    p = plan.production
    k = shot.kind
    scene = k == Kind.SCENE
    detail = k == Kind.DETAIL
    if (
        not plan.source.food
        or p.locked_anchor == "center"
        or not 0.27 <= subject.width / subject.height <= 0.88
    ):
        return None
    if not scene and any(t.use == "view" for t in p.takes):
        return None
    whole = any(t.use == "whole" for t in p.takes)
    arcs = [] if whole else rim_indices(p.takes, 4 if p.edition >= 12 else 2)
    ids = []
    if detail:
        ids = sorted(
            (i for i, t in enumerate(p.takes) if t.use == "macro"),
            key=lambda i: (p.takes[i].source == "detail", bool(p.takes[i].rim), p.takes[i].quality),
            reverse=True,
        )[: 3 if p.edition >= 12 and len(arcs) >= 3 else 2]
        if len(ids) < 2:
            return None
    elif not (arcs or whole):
        return None
    story = plan.creative.story
    side = p.locked_anchor or frame.anchor
    if side == "center":
        side = "right" if scene else "left"
    # 绿色图鉴的底部给通栏副标题，其余用带实拍碗沿的前景。
    footer = detail and bool(shot.text.subtitle)
    bottom = 1340 if footer else 1450
    count = len(shot.text.headline)
    winner = None
    for tilt in (0,) if scene or detail or p.locked_anchor else (4, 6, 8):
        angle = radians(tilt)
        ratio = subject.width / subject.height
        projected = (ratio * cos(angle) + sin(angle)) / (cos(angle) + ratio * sin(angle))
        for height in range(bottom - 84, 1050, -24):
            width = round(projected * height)
            x = max(578, 80 + width + 38)
            r = 1528
            usable = r - x
            if usable < 510:
                continue
            lines = 1 if count <= 4 or (detail and count <= 8) else 2
            em = min(185 if not detail else 153, usable / max(1, (count + lines - 1) // lines))
            if em < 48:
                continue
            top = 292 if scene else 172 if detail else 184
            th = round(em * (1.17 if lines == 1 else 2.55))
            heading = (x, top, r, top + th)
            cap = (174, 1435, 1426, 1516) if footer else (x, heading[3] + 75, r, heading[3] + 162)
            start = (heading if footer else cap)[3] + 82
            end = bottom - 30
            if end - start < 355:
                continue
            windows = []
            tray = None
            if detail:
                # 不同直径的两只镜头沿对角线排开，四周留出边框和阴影。
                span = min(524, round(usable * 0.77), round((end - start - 94) / 1.88))
                if span < 212:
                    continue
                small = round(span * 0.88)
                windows = [
                    (x + 22, start, x + 22 + span, start + span),
                    (r - small - 30, end - small, r - 30, end),
                ]
                if len(ids) == 3:
                    span = min(326, (end - start - 70) // 2, (usable - 68) // 2)
                    if span < 203:
                        continue
                    small = round(span * 0.87)
                    center = (start + end) // 2
                    windows = [
                        (x + 25, start, x + 25 + span, start + span),
                        (x + 42, end - span, x + 42 + span, end),
                        (r - 26 - small, center - small // 2, r - 26, center - small // 2 + small),
                    ]
            else:
                tray_w = min(usable, round((end - start) / 0.66), 710)
                if tray_w < 422:
                    continue
                u = x + (usable - tray_w) // 2
                tray = (u, end - round(0.66 * tray_w), u + tray_w, end)
            area = min(1, em / (128 if detail else 154))
            score = (
                height / 1400 * 0.51
                + area * 0.28
                + min(1, usable / 646) * 0.21
                - abs(tilt - 6) * 0.004
            )
            if winner is None or score > winner[0]:
                left = max(66, round((x - width) / 2))
                winner = (
                    score,
                    (left, bottom - height, left + width, bottom),
                    heading,
                    cap,
                    tray,
                    windows,
                    tilt,
                    lines,
                )
    if not winner:
        return None
    _, product, heading, cap, tray, windows, tilt, lines = winner
    if side == "right":

        def flip(rect):
            l, t, r, b = rect
            return SIZE - r, t, SIZE - l, b

        product, heading, cap = map(flip, (product, heading, cap))
        windows = list(map(flip, windows))
        if tray:
            tray = flip(tray)
        tilt = -tilt
    frame.anchor = side
    palette = frame.stage.palette if frame.stage else "oat"
    if scene and p.shoot:
        palette = p.shoot.palette
    elif not scene and p.mood == "auto" and plan.creative.source != "vision":
        palette = "jade" if detail else "citrus"
    if detail:
        frame.focus = "detail"
    elif not scene:
        frame.typeface = "bold"
    dish = story.prop if story.prop in ("plate", "boat") else "plate"
    if not scene and not p.fixed_dish:
        dish = "boat" if dish == "plate" else "plate"
    if scene and len(arcs) >= 3:
        # 将次选特写置于后排，靠近封边的补充素材留在受器皿遮挡的低位。
        arcs[1], arcs[2] = arcs[2], arcs[1]
    return Composition(
        free=True,
        scenery="morning" if scene else "botany" if detail else "festival",
        layout="daylight"
        if scene
        else ("herbarium" if palette == "jade" else "editorial")
        if detail
        else "broadside",
        palette=palette,
        product=product,
        heading=heading,
        caption=cap,
        angle=tilt,
        serving=dish if tray else "none",
        tray=tray,
        indices=ids,
        windows=windows,
        rim_ids=[] if not tray else arcs if scene else arcs[::-1],
        flow="column" if scene else "orbit" if detail else "diagonal",
        lines=lines,
        footer=footer,
    )


def compose_shot(plan, shot, frame, index, subject):
    p = plan.production
    if (
        index > 1
        or not shot.text
        or not p.takes
        or shot.kind == Kind.WHITE
        or p.mood == "quiet"
        or not p.props
        or shot.kind in p.omit_props
        or p.unified
    ):
        return None
    if index == 0:
        c = still_life(plan, shot, frame, subject)
        if c:
            return c
    c = solve_free(plan, shot, frame, index, subject)
    if c:
        if shot.kind == Kind.SCENE:
            c.scenery = "arcade" if index else "morning"
        elif shot.kind == Kind.FEATURE:
            c.scenery = "folio" if index else "festival"
    return c
