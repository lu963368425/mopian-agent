"""只处理模型输出的包裹和同义字段，绝不补造事实、候选或审稿分数。"""

import json
import re

from app.domain.design.models import CopyFormatError


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError
        result[name] = value
    return result


def decode(body, root):
    """接受围栏、消息文字块、已解析对象和单层 JSON 字符串转义。"""
    try:
        msg = body["choices"][0]
        if msg.get("finish_reason") in {"length", "content_filter"}:
            raise ValueError
        raw = msg["message"]["content"]
        if (
            isinstance(raw, list)
            and raw
            and all(isinstance(x, dict) and x.get("type") == "text" for x in raw)
        ):
            raw = "".join(x["text"] for x in raw)
        for _ in range(2):
            if not isinstance(raw, str):
                break
            if len(raw) > 12288:
                raise ValueError
            text = raw.strip().lstrip("\ufeff").strip()
            block = re.fullmatch(
                r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.IGNORECASE | re.DOTALL
            )
            raw = json.loads(block[1] if block else text, object_pairs_hook=_unique)
        if isinstance(raw, list) and root != "seen":
            raw = {root: raw}
        if not isinstance(raw, dict) or len(json.dumps(raw, ensure_ascii=False)) > 12288:
            raise ValueError
        if root == "drafts" and set(raw) in ({"文案"}, {"候选"}):
            raw = {root: next(iter(raw.values()))}
        if root == "drafts":
            keyed = raw.get("drafts", raw)
            if isinstance(keyed, dict) and set(keyed) <= {"场景", "细节", "减负", "选择"}:
                raw = {
                    "drafts": [
                        {"angle": angle, "feature": v}
                        if isinstance(v, str)
                        else {**v, "angle": angle}
                        for angle, v in keyed.items()
                        if v
                        and isinstance(v, (str, dict))
                        and (isinstance(v, str) or "angle" not in v)
                    ]
                }
        if not isinstance(raw.get(root), list) or len(raw[root]) > 12:
            raise ValueError
        return raw
    except (AttributeError, TypeError, KeyError, IndexError, ValueError, RecursionError):
        raise CopyFormatError("模型返回结构无效或不完整") from None


def clean_drafts(body):
    # 损坏一稿不影响其他稿件。兼容旧的主副句分隔符，但不猜测缺失的角度。
    rows = decode(body, "drafts")["drafts"]
    result = []
    aliases = {"角度": "angle", "标题": "headline", "副句": "subtitle", "副标题": "subtitle"}
    for obj in rows:
        if not isinstance(obj, dict):
            continue
        try:
            row = _unique(
                (aliases.get(k, k), v)
                for k, v in obj.items()
                if k not in {"reason", "rationale", "购买理由", "理由", "说明"}
            )
            if set(row) == {"angle", "feature"}:
                row["headline"], row["subtitle"] = re.split("[｜|]", row.pop("feature"))
        except (TypeError, ValueError):
            continue
        if isinstance(row.get("subtitle"), str):
            # 仅移除可明确识别的外附说明，留下的完整两句仍经过事实与独立评审。
            row["subtitle"] = (
                re.split(
                    r"[,，。；;\s]+(?:购买理由|创作说明|理由|说明)\s*[:：]",
                    row["subtitle"],
                    maxsplit=1,
                )[0]
                .strip()
                .rstrip("。")
            )
        if set(row) != {"angle", "headline", "subtitle"} or not all(
            isinstance(v, str) and 0 < len(v.strip()) <= 48 for v in row.values()
        ):
            continue
        result.append({k: v.strip() for k, v in row.items()})
    if rows and not result:
        raise CopyFormatError("未解析出完整的主副句")
    return result
