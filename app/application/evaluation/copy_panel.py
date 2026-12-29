"""在先验规则通过之后，匿名独立评审；最后应用有界、可撤销的个人偏好。"""

from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field

from app.application.design.ad_planning import MODEL_PREFIX
from app.application.harness.budget import BudgetExceeded
from app.application.harness.trace import stage
from app.domain.design.models import StudioError


class Mark(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str = Field(pattern=r"^[A-Z]$")
    safe: bool
    specific: int = Field(ge=0, le=3)
    reason: int = Field(ge=0, le=3)
    natural: int = Field(ge=0, le=3)


class Scorecard(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    scores: list[Mark] = Field(min_length=1, max_length=12)


def key(text):
    return sha256((text.headline + "｜" + text.subtitle).encode()).digest()


def panel(report, best, reviewer, weights):
    """返回是否可继续。审稿失败时丢弃新增视觉稿，保留本地规则审核路径。"""
    if reviewer and best:
        texts = {key(v.text): v.text for v in best.values()}
        ids = {k: chr(65 + i) for i, k in enumerate(sorted(texts))}
        data = {
            "本品线索": report.facts,
            "主卖点": report.primary,
            "消费顾虑": report.concern,
            "候选": [
                {"id": idx, "标题": texts[k].headline, "副句": texts[k].subtitle}
                for k, idx in ids.items()
            ],
        }
        with stage("selling.panel") as span:
            try:
                marks = Scorecard.model_validate(reviewer(data)).scores
                lookup = {mark.id: mark for mark in marks}
                if len(marks) != len(ids) or set(lookup) != set(ids.values()):
                    raise ValueError("遗漏或重复的选稿编号")
            except (BudgetExceeded, StudioError, OSError, ValueError) as exc:
                report.reviewer = (
                    "预算不足，沿用规则评审"
                    if isinstance(exc, BudgetExceeded)
                    else "模型评审未完成，沿用规则评审"
                )
                for name in list(best):
                    if name.startswith(("视觉创作", MODEL_PREFIX)):
                        del best[name]
            else:
                report.reviewer = "独立模型评审完成"
                for name, v in list(best.items()):
                    mark = lookup[ids[key(v.text)]]
                    if not mark.safe:
                        del best[name]
                        reason = "独立评审未通过"
                        report.rejected[reason] = report.rejected.get(reason, 0) + 1
                        continue
                    if report.process:
                        # P8 所有作者共用同一量表。避免特定本地措辞多次命中奖励词。
                        rhythm = v.scores.get("阅读节奏", 0)
                        extra = v.scores.get("信息增量", 0)
                        v.scores = {
                            "阅读节奏": rhythm,
                            "信息增量": min(2, max(0, extra)),
                            **({"具体接口": 3} if "具体接口" in v.scores else {}),
                        }
                    else:
                        v.scores.pop("动机契合", None)
                        v.scores.pop("场景关联", None)
                        if "回应顾虑" in v.scores:
                            v.scores["回应顾虑"] = min(1, v.scores["回应顾虑"])
                    v.scores.update(
                        {
                            "辨识度": 2 * mark.specific,
                            "购买理由": 3 * mark.reason,
                            "自然度": 2 * mark.natural,
                        }
                    )
            span.set_attribute("mopian.review_count", len(texts))
            span.set_attribute("mopian.review_status", report.reviewer)
    for name, v in best.items():
        if weight := weights.get(name):
            bounded = max(-3, min(3, weight))
            report.preference[name] = bounded
            v.scores["同类文案偏好"] = bounded
