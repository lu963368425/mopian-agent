"""把检索到的设计资料、视觉建议和明确的用户偏好转成空景参数。"""

from app.domain.design.art import Stage

SURFACES = {
    "木纹": "oak",
    "木质": "oak",
    "木桌": "oak",
    "玻璃": "glass",
    "大理石": "stone",
    "石台": "stone",
    "纸艺": "paper",
    "丝缎": "satin",
}
PATTERNS = {
    "拱门": "arch",
    "拱廊": "arch",
    "放射": "rays",
    "折纸": "folds",
    "光轨": "orbit",
    "百叶": "lattice",
    "窗影": "lattice",
    "涟漪": "ripple",
    "水波": "ripple",
    "波浪": "wave",
    "阶梯": "terrace",
}
PALETTES = {
    "暖金": "amber",
    "暖橙": "amber",
    "琥珀": "amber",
    "冰蓝": "cobalt",
    "粉色": "rose",
    "翡翠": "jade",
    "薄荷": "jade",
    "米白": "oat",
    "湖蓝": "lagoon",
    "黄青": "citrus",
}


def recolor(stage, style):
    return stage.model_copy(
        update={"palette": {"garden": "jade", "warm": "amber", "cool": "cobalt"}[style]}
    )


def compose_stage(frame, default, role, request, ratio, sample, used):
    base = default.stage
    suggestion = frame.stage or base
    params = suggestion.model_dump()
    if suggestion.pattern in used and base.pattern not in used:
        params["pattern"] = base.pattern
    # 主海报遵循明确的色调和布景指令。其余分镜允许在同一系列中换景。
    if role == "scene":
        for key, choices in (("surface", SURFACES), ("pattern", PATTERNS), ("palette", PALETTES)):
            for term, value in choices.items():
                if term in request:
                    params[key] = value
                    break
    span = sample.span if sample else 82
    offset = max(-6, min(6, round((span - 82) * 0.22 + (ratio - 0.64) * 6)))
    params["horizon"] = max(56, min(87, suggestion.horizon + offset))
    if frame.anchor == "center":
        params["layers"] = min(params["layers"], 4)
    return Stage.model_validate(params)


def describe(stage):
    """生成模型仅提供低频环境光色，不允许传入模型或用户提供的任意文本。"""
    color = {
        "amber": "warm amber and apricot",
        "jade": "mint and ivory",
        "lagoon": "pale sea blue",
        "rose": "pearl blush",
        "cobalt": "icy blue",
        "oat": "warm sand and cream",
        "citrus": "sunny yellow with teal reflections",
    }[stage.palette]
    pattern = {
        "arch": "arched curves",
        "rays": "radial rays",
        "folds": "soft folds",
        "orbit": "concentric arcs",
        "lattice": "light through blinds",
        "ripple": "caustic reflections",
        "wave": "flowing waves",
        "terrace": "stepped shadows",
    }[stage.pattern]
    surface = {
        "stone": "satin stone",
        "oak": "wooden",
        "glass": "reflective glass",
        "paper": "matte paper",
        "satin": "satin",
    }[stage.surface]
    side = "left" if stage.angle >= 0 else "right"
    return (
        f"{color} seamless studio wall, {stage.layers} layers of abstract {pattern} made of light alone, "
        f"{surface} tabletop starting {stage.horizon}% down the frame, soft {side} light at {abs(stage.angle)} degrees"
    )
