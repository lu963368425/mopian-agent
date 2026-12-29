"""仅兼容可无歧义映射的分镜表示法。额外文本、越权字段不进入渲染器。"""

import json
import re

from pydantic import ValidationError

from app.domain.design.art import Frame

ROLES = ("scene", "feature", "detail")
TAGS = {"主海报": "scene", "场景海报": "scene", "卖点图": "feature", "细节图": "detail"}
ALIASES = {
    "anchor": {
        "左": "left",
        "左侧": "left",
        "中": "center",
        "居中": "center",
        "右": "right",
        "右侧": "right",
    },
    "focus": {"品名": "name", "场景": "occasion", "卖点": "feature", "细节": "detail"},
    "flow": {"侧排": "column", "通栏": "band", "对角": "diagonal", "错落特写": "orbit"},
}


def integer(value, percent=False):
    if isinstance(value, str) and re.fullmatch(
        r"-?\d{1,3}" + ("%?" if percent else ""), value.strip()
    ):
        return int(value.strip().rstrip("%"))
    return value


def unwrap(raw):
    if isinstance(raw, str) and len(raw) <= 4096:
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError  # noqa: TRY004 - 与分镜校验失败统一处理
    if len(raw) == 1 and set(raw) & {"story", "storyboard"}:
        raw = next(iter(raw.values()))
    if not isinstance(raw, dict):
        raise ValueError  # noqa: TRY004
    data = dict(raw)
    frames = data.pop("frames", {})
    if isinstance(frames, list) and len(frames) <= 3:
        pairs = []
        for row in frames:
            if not isinstance(row, dict) or not isinstance(row.get("role"), str):
                raise ValueError  # noqa: TRY004
            pairs.append((row["role"], {k: v for k, v in row.items() if k != "role"}))
    elif isinstance(frames, dict):
        pairs = frames.items()
    else:
        raise ValueError
    result = {}
    for name, frame in [*data.items(), *pairs]:
        role = TAGS.get(name, name)
        if role in result or role not in ("family", "prop", *ROLES):
            raise ValueError
        result[role] = frame
    return result


def frame_for(role, raw):
    if not isinstance(raw, dict) or raw.keys() - Frame.model_fields.keys():
        return None
    frame = {
        "setting": dict(zip(ROLES, ("sunlit", "comic", "botanical"), strict=True))[role],
        **raw,
    }
    for key, choices in ALIASES.items():
        v = raw.get(key)
        if isinstance(v, str):
            frame[key] = choices.get(v.strip(), v.strip().lower())
    for key in ("scale", "split", "lift"):
        if key in raw:
            frame[key] = integer(raw[key], True)
    try:
        return Frame.model_validate(frame)
    except ValidationError as exc:
        # 必要的视觉判断必须由模型给出。只有可选参数可以单独回落到设计库。
        for error in exc.errors(include_input=False):
            if (
                not error["loc"]
                or error["loc"][0] in ("anchor", "focus", "setting")
                or error["type"] == "extra_forbidden"
            ):
                return None
            frame.pop(error["loc"][0], None)
        return Frame.model_validate(frame)
