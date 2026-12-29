"""商品级创意简报。偏好是创意约束，只有绑定到本品的资料才是商品事实。"""

import colorsys
import re

import numpy as np
from PIL import Image

from app.application.design.art_direction import preference
from app.application.design.copywriting import category
from app.application.design.scenery import PALETTES
from app.domain.design.art import CreativeDirection
from app.domain.design.models import Kind

TONES = {
    "克制精致": ("高端|轻奢|克制|简约|极简|高级|杂志", "oat", "editorial"),
    "清透自然": ("清透|自然|植物|清新|国风", "jade", "studio"),
    "鲜明活力": ("动感|年轻|活泼|运动|漫画|复古|撞色", "citrus", "graphic"),
    "冷静科技": ("理性|极客|科技|硬朗|未来", "cobalt", "studio"),
    "柔和细腻": ("柔和|温柔|浪漫|柔美", "rose", "editorial"),
}
MOODS = {
    "warm": "amber",
    "garden": "jade",
    "silk": "rose",
    "quiet": "oat",
    "prism": "cobalt",
    "pop": "citrus",
}
COLOR = {
    "红色": "rose",
    "粉色": "rose",
    "紫色": "rose",
    "蓝色": "cobalt",
    "青色": "lagoon",
    "绿色": "jade",
    "橙色": "amber",
    "黄色": "citrus",
}


def colors(photo):
    """色相分箱后取实拍中位色。边界背景、半透明和微小色块不用于卖点。"""
    im = photo.convert("RGBA")
    im.thumbnail((176, 176), Image.Resampling.BOX)
    rgba = np.asarray(im)
    mask = rgba[:, :, 3] > 241
    area = int(mask.sum())
    if area < 1300 or mask.mean() > 0.95:
        return "", None, 0
    rgb = rgba[:, :, :3].astype("f")
    hi, lo = rgb.max(2), rgb.min(2)
    d = hi - lo
    r, g, b = rgb.transpose(2, 0, 1)
    hue = (np.arctan2(1.73205 * (g - b), 2 * r - g - b) * 180 / np.pi) % 360
    chroma = (d >= 46) & (hi >= 94) & (lo < 207)
    bins = np.digitize(hue, [16, 43, 69, 159, 189, 253, 297, 337])
    groups = {}
    for i, label in enumerate(
        ("红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "粉色", "红色")
    ):
        groups[label] = groups.get(label, False) | ((bins == i) & chroma)
    neutral = d < 20
    groups.update(
        {
            "黑色": neutral & (hi < 62),
            "深灰": neutral & (hi >= 62) & (hi < 116),
            "浅灰": neutral & (lo >= 145) & (hi < 220),
            "白色": neutral & (lo >= 220),
        }
    )
    name, region = max(groups.items(), key=lambda item: int((item[1] & mask).sum()))
    region = region & mask
    fraction = round(float(region.sum() / area), 3)
    if fraction < 0.16:
        return "", None, 0
    sample = tuple(int(v) for v in np.median(rgb[region], axis=0))
    if name == "红色" and sample[1] > 118 and sample[2] > 118:
        name = "粉色"
    occupied = sum(cell.sum() > 0.03 * area for cell in np.array_split(region, 4))
    # 低置信样本可以提示布景色板，不能写在广告上。
    enough = fraction >= (0.45 if name in COLOR else 0.62) and occupied >= 3
    if name in COLOR and colorsys.rgb_to_hsv(*sample)[1] < 0.24:
        enough = False
    return name if enough else "", sample, fraction


def analyze(plan, folder, request, rules, sources=()):
    p, m = plan.production, plan.marketing
    x, y, r, b = plan.source.package
    with Image.open(folder / "cutout.png") as im:
        color, sample, fraction = colors(im.crop((x, y, r, b)))
    if plan.profile.foreground and plan.profile.foreground.restored:
        color = ""
    key = category(plan.profile)
    # 否定偏好不作为风格指令。只处理经记忆模块过滤过的枚举，不复用原始品牌输入。
    positive = re.sub(r"(?:不要|避免|别用|拒绝)[^，。；、\n]{0,12}", "", request)
    explicit = next(
        (name for name, (pattern, _, _) in TONES.items() if re.search(pattern, positive)), None
    )
    remembered = {
        "jade": "清透自然",
        "rose": "柔和细腻",
        "citrus": "鲜明活力",
        "cobalt": "冷静科技",
        "oat": "克制精致",
    }.get(rules.palette) or {"graphic": "鲜明活力", "editorial": "克制精致"}.get(rules.strategy)
    tone = (
        explicit
        or remembered
        or (
            "鲜明活力"
            if key in ("小零食", "运动鞋", "游戏耳机")
            else "柔和细腻"
            if key in ("唇妆", "香水", "彩妆", "护肤品")
            else "冷静科技"
            if key in ("键盘", "音箱", "充电宝", "鼠标", "充电器", "头戴式耳机")
            else "清透自然"
            if key in ("随行杯", "水瓶")
            else "克制精致"
        )
    )
    palette = next((v for t, v in PALETTES.items() if t in positive), None)
    prescribed = rules.palette or palette or MOODS.get(preference(positive))
    if not plan.brief.auto_style:
        prescribed = (
            rules.palette
            or {"warm": "amber", "cool": "lagoon", "garden": "jade"}[plan.brief.style.value]
        )
    board = p.director = CreativeDirection(
        tone=tone,
        origin="用户指定"
        if explicit
        else ("、".join(sources) or "品牌记忆")
        if rules.palette or rules.strategy or rules.face
        else "本品视觉建议",
        palette=prescribed or (None if explicit else COLOR.get(color)) or TONES[tone][1],
        swatch=sample,
        color=color,
        fraction=fraction,
        ratio=max(0.001, round((r - x) / (b - y), 3)),
    )
    if color:
        board.evidence[color] = "实拍主体色域"
    if m:
        if m.research:
            for fact in m.research.facts:
                if fact not in m.research.conflicts:
                    board.evidence[fact] = "同款资料"
        for fact in [*m.visual_facts, m.cue]:
            if fact and (not m.research or fact not in m.research.conflicts):
                board.evidence.setdefault(fact, "本品外观线索")
        if m.label_fact and (not m.research or m.label_fact not in m.research.conflicts):
            board.evidence.setdefault(m.label_fact, "本品包装或资料")
    # 临时选择的冷暖风格不写成跨会话的色板锁。
    if rules.palette:
        p.locked_palette = rules.palette
    return board


def direct_campaign(plan):
    p, m = plan.production, plan.marketing
    board = p.director
    if not board:
        return
    sale = m.selling if m else None
    if (
        sale
        and sale.process
        and sale.process.observation
        in ("已确认", "试色色块与本品交叉确认", "本品文字与实拍交叉确认")
    ):
        for fact in sale.process.seen:
            board.evidence.setdefault(fact, "本品视觉模型")
    if p.locked_palette:
        board.palette = p.locked_palette
    elif plan.creative.source == "vision" and plan.creative.story.scene.stage:
        board.palette = plan.creative.story.scene.stage.palette
    if p.strategy == "auto":
        p.strategy = TONES[board.tone][2]
    if not p.locked_palette and plan.brief.auto_style and plan.creative.source != "vision":
        p.shoot.palette = board.palette
    board.priorities = {
        "scene": board.tone + " · " + ("横向展开" if board.ratio > 1.24 else "突出主体轮廓"),
        "feature": (sale.primary if sale and sale.primary and sale.choice else "实拍展示"),
        "detail": "独立实拍" if any(t.source == "detail" for t in p.takes) else "观察可见细节",
    }
    if (
        m
        and m.research
        and m.research.angle
        and sale
        and m.research.basis == sale.primary
        and sale.choice
    ):
        board.priorities["feature"] += " · " + m.research.angle
    for role in (Kind.SCENE, Kind.FEATURE, Kind.DETAIL):
        f = getattr(plan.creative.story, role)
        if plan.creative.source == "vision" and role not in plan.creative.story.recovered_roles:
            continue
        if p.locked_anchor:
            f.anchor = p.locked_anchor
        if f.stage and not p.unified:
            f.stage = f.stage.model_copy(update={"palette": board.palette})
        if not p.unified and not p.locked_anchor:
            f.flow = (
                "band"
                if board.ratio > 1.30
                else "orbit"
                if role == Kind.DETAIL
                else "diagonal"
                if role == Kind.FEATURE and board.tone == "鲜明活力"
                else "column"
            )
