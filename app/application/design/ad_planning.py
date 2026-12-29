"""P8 卖点图策划。照片只给视觉端，文字端只收到受控依据与写法摘要。"""

import re
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from PIL import Image

from app.application.design.copy_revision import decisions, review_feature
from app.application.design.marketing import grounded_feature
from app.application.evaluation.copy_review import compact
from app.application.harness import active
from app.application.harness.budget import BudgetExceeded
from app.application.harness.trace import stage
from app.domain.design.models import CopyFormatError, CopyProcess, ModelHTTPError, StudioError

ANGLES = ("场景", "减负", "细节", "选择")
# 让视觉模型在本品主线索之外识别可用部位。可见不代表具备某种性能。
DETAILS = {
    "圆形耳塞": ("开盖收纳盒", "盒侧有挂扣", "长柄耳塞", "圆形面板"),
    "唇妆试色": ("膏体斜切面", "膏体旁有涂抹色块", "真人上唇实拍", "多支并排"),
    "自带线": ("顶部线缆成环", "圆角机身", "可见数字显示屏"),
    "镜头全包": ("独立镜头开孔", "直边", "细金纹"),
    "明亮键位": ("独立数字区", "圆形键帽"),
    "上肩效果": ("双提手", "外侧口袋"),
    "可调节肩带": ("双提手", "外侧口袋"),
    "深调头梁": ("头梁内侧衬垫", "耳罩侧面有麦杆"),
    "安全锁扣": ("杯盖提环", "侧面刻度"),
}
DETAIL_TERMS = {
    "挂扣|挂钩|挂环|扣环|挂包|扣在": "盒侧有挂扣",
    "真人试色|上唇实拍|实拍上唇|唇上实拍|真人上唇": "真人上唇实拍",
    "斜切|斜面": "膏体斜切面",
    "成环|线环|环形线": "顶部线缆成环",
    "数字屏|数显|显示屏": "可见数字显示屏",
    "圆角": "圆角机身",
    "色块|试色笔触": "膏体旁有涂抹色块",
}
MODEL_PREFIX = "DeepSeek · "


# 补充选择依据时只询问底图确实能展现的部件，禁止推导容量、材质和性能。
VISIBLE = {
    "手机壳": ("独立镜头开孔", "直边", "细金纹"),
    "入耳式耳机": ("开盖收纳盒", "盒侧有挂扣", "长柄耳塞"),
    "头戴式耳机": ("头梁内侧衬垫", "耳罩侧面有麦杆"),
    "游戏耳机": ("头梁内侧衬垫", "耳罩侧面有麦杆"),
    "手提包": ("双提手", "外侧口袋"),
    "背包": ("外侧口袋", "双肩带"),
    "充电宝": ("可见数字显示屏", "圆角机身"),
    "键盘": ("独立数字区", "圆形键帽"),
    "随行杯": ("杯盖提环", "侧面刻度"),
    "水瓶": ("杯盖提环", "侧面刻度"),
    "唇妆": ("膏体斜切面", "膏体旁有涂抹色块"),
}


def _observe(provider, source, primary, *, category=""):
    labels = list(dict.fromkeys([primary, *DETAILS.get(primary, ()), *VISIBLE.get(category, ())]))
    options = {f"F{i}": label for i, label in enumerate(labels, 1)}
    return _confirm(provider, source, options)


def _confirm(provider, source, options):
    with Image.open(source) if isinstance(source, Path) else nullcontext(source) as photo:
        raw = provider.observe_ads(photo, options)
    seen = raw.get("seen")
    conflict = raw.get("conflict")
    if not all(
        isinstance(xs, list)
        and len(xs) <= len(options)
        and all(isinstance(i, str) and i in options for i in xs)
        for xs in (seen, conflict)
    ) or set(seen).intersection(conflict):
        raise CopyFormatError("商品事实编号不完整")
    return [v for k, v in options.items() if k in seen], "F1" in conflict


def discover_fact(report, provider, source, category):
    """缺主线索时只核实本品类白名单，禁止把竞品标题拿来补事实。"""
    from app.application.design.appearance import VIEWS

    process = report.process = CopyProcess()
    anchors = [cue for _, cue, _, _ in VIEWS.get(category, ()) if cue and cue != "非商品"]
    if not anchors or source is None:
        process.observation = "没有可核对的本品线索"
        return
    run = active.get()
    if run and run.budget.limits.requests - run.budget.requests < 3:
        process.observation = "预算不足"
        return
    labels = list(dict.fromkeys(anchors + [v for k in anchors for v in DETAILS.get(k, ())]))
    with stage("selling.discover"):
        try:
            seen, _ = _confirm(provider, source, {f"F{i}": v for i, v in enumerate(labels, 1)})
        except (StudioError, OSError) as exc:
            process.observation = _status(exc)
            return
    process.seen = seen
    choices = [v for v in anchors if v in seen]
    if not choices:
        process.observation = "未确认主卖点"
        return
    report.primary = choices[0]
    report.facts.append(report.primary)
    return seen, False


def _status(exc):
    if isinstance(exc, BudgetExceeded):
        return "预算不足"
    if isinstance(exc, ModelHTTPError):
        return f"HTTP {exc.status}" + (f" / {exc.code}" if exc.code else "")
    return "响应格式无效" if isinstance(exc, CopyFormatError) else "请求失败"


def _verified(row, report, profile):
    h, s = row["headline"], row["subtitle"]
    if re.search(r"[|｜\r\n]", h + s):
        return None, "", "主副句格式"
    value = compact(h + s)
    if any(
        re.search(term, value) and label not in report.process.seen
        for term, label in DETAIL_TERMS.items()
    ):
        return None, "", "附加细节无依据"
    if any(
        label in value and label not in report.facts
        for label in (
            "独立数字区",
            "圆形键帽",
            "双肩带",
            "双提手",
            "外侧口袋",
            "杯盖提环",
            "侧面刻度",
            "独立镜头开孔",
            "头梁内侧衬垫",
        )
    ):
        return None, "", "画面部件未核实"
    if re.search(
        "找回耳机|防丢|定位|承重|当提手|上飞机|航空|登机|多设备|瓦快充|不挑肤|不粘杯|提气色|不硌",
        value,
    ):
        return None, "", "额外功能或效果"
    return review_feature(
        h + "｜" + s,
        report.primary,
        report.facts,
        profile,
        report.concern,
        partial(grounded_feature, seen=report.process.seen),
    )


def plan_angles(
    report, provider, source, profile, category, hits, proposals, observation=None, *, tone=""
):
    """就地追加核验通过的候选。返回独立审稿入口，缺少事实时不发起下游调用。"""
    process = report.process = CopyProcess()
    if source is None:
        process.observation = "缺少底图"
        return
    run = active.get()
    if run and run.budget.limits.requests - run.budget.requests < (2 if observation else 3):
        process.observation = "预算不足"
        return
    with stage("selling.observe"):
        try:
            seen, conflict = observation or _observe(
                provider, source, report.primary, category=category if tone else ""
            )
        except (StudioError, OSError) as exc:
            process.observation = _status(exc)
            return
    process.seen = seen
    if conflict:
        process.observation = "与本品依据冲突"
        return
    if report.primary in seen:
        process.observation = "已确认"
    elif report.primary == "唇妆试色" and category == "唇妆" and "膏体旁有涂抹色块" in seen:
        process.observation = "试色色块与本品交叉确认"
    elif report.primary == "自带线" and "顶部线缆成环" in seen and "自带线" in profile._copy_cues:
        # 只见线缆不能断定集成充电线。须同时有同一商品 OCR 命中的自带线短语。
        process.observation = "本品文字与实拍交叉确认"
    else:
        process.observation = "未确认主卖点"
        return
    report.facts.extend(v for v in seen if v not in report.facts)
    decision = decisions().get(report.primary)
    anchor = decision.anchor if decision else report.primary
    if report.primary == "唇妆试色" and "真人上唇实拍" not in seen:
        anchor = "试色"
    from app.application.design.copy_identity import overlap

    brief = {
        "品类": category,
        "本品依据": report.facts,
        "画面可见": seen,
        "必含短语": anchor,
        **(
            {
                "试色说明": "标题点明唇色或膏体，副句含试色。围绕单支膏体与试色之间的色彩关系，给读者一个具体选色动作。禁止复述取证标签，禁止“挑唇色别只看膏体”“选你想要的深浅”。禁止臆测色号、真人试色、上唇效果、并排比较多支、穿搭及换心情。"
            }
            if anchor == "试色"
            else {}
        ),
        "避开已有标题": [p.headline for _, p in proposals][:6],
        "购买顾虑": report.concern,
        "购买动机": report.motive,
        "写法参考": [h.move for h in hits[:1]],
        "情境联想": list(decision.setting[:4]) if decision else [],
        "动作联想": list(decision.action[:4]) if decision else [],
    }
    if tone:
        brief["品牌语气"] = tone
        brief["写作要求"] = (
            "从一项已核验的差异出发，让读者知道何时用、如何选、少做哪一步。四稿分别回应使用时机、选购比较、造型搭配和真实细节。标题避免照抄物品位置，禁止虚构数据、效果或买家体验。"
        )
    with stage("selling.angles") as span:
        try:
            lines = provider.write_angles(brief)
        except (StudioError, OSError) as exc:
            process.writing = _status(exc)
            return
        process.writing = "已返回" if lines else "无候选"
        process.returned = len(lines)

        def fingerprint(pair):
            return compact(pair.headline + pair.subtitle).lower()

        used = {fingerprint(pair) for _, pair in proposals}
        chosen = set()
        for line in lines:
            angle = line["angle"]
            if angle not in ANGLES or angle in chosen:
                reason = "角度重复或未知"
            else:
                pair, edit, reason = _verified(line, report, profile)
                if pair and overlap(fingerprint(pair), [fingerprint(p) for _, p in proposals]):
                    pair, reason = None, "与已有候选近似"
                if pair and fingerprint(pair) not in used:
                    name = MODEL_PREFIX + angle
                    proposals.append((name, pair))
                    if edit:
                        report.edits[name] = edit
                    process.passed += 1
                    used.add(fingerprint(pair))
                    chosen.add(angle)
                    continue
                reason = reason or "与已有文案重复"
            process.reasons[reason] = process.reasons.get(reason, 0) + 1
        span.set_attribute("mopian.drafts", len(lines))
        span.set_attribute("mopian.accepted", process.passed)
    return provider.blind_review if lines else None
