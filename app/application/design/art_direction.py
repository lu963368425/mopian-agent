"""从允许的材质、字形及构图语汇搭配方案。模型不提供字体路径或绘制代码。"""

import re

from app.domain.design.art import ArtDirection
from app.domain.design.models import Kind, Style

# 主视觉、卖点和细节分工。布景及配色仍由分镜与实物比例驱动。
FAMILIES = {
    "snack": ("warm", "pop", "garden"),
    "beauty": ("silk", "warm", "garden"),
    "digital": ("prism", "quiet", "prism"),
    "living": ("warm", "garden", "quiet"),
    "general": ("quiet", "prism", "warm"),
}
MEDIA = {
    "warm": ("sidelight", "linen", "ribbon"),
    "pop": ("sunburst", "ink", "grain"),
    "garden": ("floral", "linen", "ink"),
    "quiet": ("linen", "grain", "sidelight"),
    "prism": ("foil", "ribbon", "grain"),
    "silk": ("ribbon", "foil", "linen"),
}
FACES = {
    "warm": ("heavy", "display", "book"),
    "pop": ("heavy", "display", "heavy"),
    "garden": ("brush", "book", "heavy"),
    "quiet": ("book", "heavy", "book"),
    "prism": ("heavy", "display", "book"),
    "silk": ("book", "brush", "heavy"),
}


def preference(request):
    for pattern, mood in [
        ("极简|简约|克制|不要装饰|无装饰", "quiet"),
        ("国风|花叶|清新|植物", "garden"),
        ("撞色|波普|漫画|复古", "pop"),
        ("质感柔光|丝绸|柔美", "silk"),
        ("科技|冷调|冰蓝", "prism"),
        ("暖光|暖色|暖金|暖调", "warm"),
    ]:
        if re.search(pattern, request):
            return mood
    return "auto"


def art_direct(plan, request):
    p = plan.production
    if p.edition >= 8:
        match = re.search(
            r"(?:主体|商品|包装)(?:位置)?(?:放在|靠|偏|居|放)?([左右中])|靠([左右])|居(中)", request
        )
        if match:
            p.locked_anchor = {"左": "left", "右": "right", "中": "center"}[
                next(x for x in match.groups() if x)
            ]
    p.mood = preference(request)
    for pattern, face in [
        ("手写|书法|毛笔|楷书", "brush"),
        ("粗体|大字|大标题|粗黑|特黑", "heavy"),
        ("黄油体|紧凑字体", "display"),
        ("中黑|常规字体", "book"),
    ]:
        if re.search(pattern, request):
            p.title_face = face
            break
    story = plan.creative.story
    if plan.campaign and not p.unified and p.mood == "auto" and plan.creative.source != "vision":
        if not re.search(
            r"(?:主体|商品|包装)(?:位置)?(?:放在|靠|偏|居|放)?[左右中]|靠[左右]|居中", request
        ):
            art = plan.references.art if plan.references else None
            story.scene.anchor = (
                art.advice.anchor
                if p.edition >= 9 and art and art.source in ("vision", "reviewed")
                else "right"
            )
        story.feature.anchor = story.detail.anchor = p.locked_anchor or "left"
        if plan.brief.auto_style and plan.profile.color in {"橙色", "暖棕色", "黄色", "红色"}:
            from app.application.design.creative import select_style

            plan.brief.style = Style.WARM
            select_style(story, Style.WARM)


def treatment(plan, shot, frame, index):
    p = plan.production
    role = (Kind.SCENE, Kind.FEATURE, Kind.DETAIL).index(shot.kind)
    family = plan.creative.story.family
    mood = FAMILIES[family][0 if p.unified else role]
    if p.mood != "auto" and (role == 0 or p.unified or p.mood == "quiet"):
        mood = p.mood
    elif role == 0 and not plan.brief.auto_style:
        mood = {"warm": "warm", "garden": "garden", "cool": "prism"}[plan.brief.style]
    elif (
        not p.unified
        and (not plan.campaign or plan.creative.source == "vision")
        and frame.stage
        and role != 2
    ):
        mood = {"cobalt": "prism", "rose": "silk", "jade": "garden", "citrus": "pop"}.get(
            frame.stage.palette, mood
        )
    material = MEDIA[mood][index]
    face = FACES[mood][index]
    if shot.text and len(shot.text.headline) > 9:
        face = "display"
    if p.title_face != "auto":
        face = p.title_face
    if p.repairs.get(shot.kind) == "weak_type":
        face = "heavy"
    accent = {
        "warm": "swoosh",
        "pop": "rays",
        "garden": "seal",
        "quiet": "none",
        "prism": "rule",
        "silk": "rule",
    }[mood]
    if index == 1 and accent != "none":
        accent = "rule"
    if not shot.text or frame.anchor == "center":
        accent = "none"
    inset = "none"
    if not p.unified and plan.campaign and frame.anchor != "center" and p.mood != "quiet":
        inset = ("oval", "print", "medallion")[role]
    return ArtDirection(mood=mood, face=face, material=material, accent=accent, frame=inset)
