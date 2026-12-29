"""从实物比例、分镜和用户偏好生成共享的空棚拍摄参数。"""

from app.application.design.scenery import PALETTES
from app.application.prompts.registry import prompt
from app.domain.design.art import Shoot

SURFACES = {
    "oak": "fine-grained wooden",
    "glass": "glossy glass",
    "stone": "honed limestone",
    "paper": "matte paper",
    "satin": "satin",
    "marble": "subtly veined marble",
    "ceramic": "smooth ceramic",
}


def commission(plan, request):
    p = plan.production
    frame = plan.creative.story.scene
    stage = frame.stage
    x, y, r, b = plan.source.package
    ratio = (r - x) / (b - y)
    palette = stage.palette if stage else "oat"
    if not plan.brief.auto_style or plan.creative.source != "vision":
        palette = {"warm": "amber", "cool": "lagoon", "garden": "jade"}[plan.brief.style.value]
    if plan.brief.auto_style:
        palette = next((v for word, v in PALETTES.items() if word in request), palette)
    key = "right" if stage and stage.angle < 0 else "left"
    if "右侧光" in request or "右侧打光" in request:
        key = "right"
    elif "左侧光" in request or "左侧打光" in request:
        key = "left"
    surface = stage.surface if stage else "stone"
    for word, choice in (
        ("大理石", "marble"),
        ("玻璃", "glass"),
        ("陶瓷", "ceramic"),
        ("木质", "oak"),
        ("木纹", "oak"),
        ("木桌", "oak"),
        ("木台", "oak"),
        ("石板", "stone"),
        ("石台", "stone"),
        ("缎面", "satin"),
    ):
        if word in request:
            surface = choice
            break
    modifier = {"diagonal": "strip", "window": "window", "halo": "diffuse"}.get(
        frame.light_axis, "window"
    )
    if "柔光" in request or "漫射" in request or p.mood == "quiet":
        modifier = "diffuse"
    elif "窗" in request:
        modifier = "window"
    elif "光束" in request or "硬光" in request:
        modifier = "strip"
    horizon = (stage.horizon if stage else 72) + (3 if ratio < 0.74 else -6 if ratio > 1.2 else 0)
    return Shoot(
        key=key,
        modifier=modifier,
        surface=surface,
        palette=p.locked_palette or palette,
        horizon=max(55, min(82, horizon)),
        focal=85 if ratio < 0.74 else 50 if ratio > 1.2 else 70,
        backlit="逆光" in request,
    )


def stage_brief(plan):
    p = plan.production
    cam = p.shoot
    anchor = p.locked_anchor or plan.creative.story.scene.anchor
    colors = {
        "amber": "warm honey and soft peach",
        "jade": "sage and cream",
        "lagoon": "cool ice blue",
        "cobalt": "pale periwinkle",
        "rose": "blush and ivory",
        "oat": "warm champagne",
        "citrus": "butter yellow",
    }
    source = {
        "strip": "a narrow angled strip softbox",
        "window": "a window with broad diagonal penumbra",
        "diffuse": "a large diffused softbox",
    }[cam.modifier]
    setup = prompt(
        "shoot",
        color=colors[cam.palette],
        material=SURFACES[cam.surface],
        horizon=cam.horizon,
        lens=cam.focal,
        source=source,
        side=cam.key,
        fill="bright backlight" if cam.backlit else "subtle bounced fill",
        anchor=anchor,
    )
    return prompt(
        "stage",
        base=setup,
        corner={"left": "top right", "right": "top left", "center": "top center"}[anchor],
    )
