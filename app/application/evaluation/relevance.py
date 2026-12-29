"""复核所有自动文案，包括本地候选、合并稿和返工稿。"""

import re

from app.application.design.copywriting import category
from app.domain.design.models import Copy, Kind

CONFLICTS = {
    "唇妆": "压盘|粉盘|眼影|腮红|眉笔|睫毛|刷毛|粉扑|衣服|穿搭|衬衫|衣柜|换装",
    "彩妆": "衣服不用换|衬衫|通勤装|上衣",
    "护肤品": "眼影盘|试唇色|睫毛刷|衣服不用换",
    "香水": "试唇色|眼影盘|粉扑",
    "手机壳": "调音|耳罩|键帽|表带",
    "音箱": "耳罩|头梁|耳塞|键帽|表带",
    "游戏耳机": "键帽|表带|充电宝",
}
LIP_FACTS = {
    "真人|唇部试色|上唇|实涂": "真人上唇实拍",
    "并排|多支|哪一支|哪支|多款|多色": "多支并排",
    "斜切|斜面": "膏体斜切面",
    "试色|色样": "唇妆试色",
    "色块|笔触": "膏体旁有涂抹色块",
    "礼盒": "礼盒外观",
}


def red_accent(subject):
    """只描述图中可见色域，不据此断定色号、质地或真人试色效果。"""
    import numpy as np

    thumb = subject.convert("RGBA")
    thumb.thumbnail((224, 224))
    r, g, b, a = np.array(thumb, dtype=np.int16).transpose(2, 0, 1)
    mask = a > 220
    red = (r > 95) & (r - g > 45) & (r - b > 36) & (abs(g - b) < 36)
    return bool(mask.sum() and (mask & red).sum() >= 0.12 * mask.sum())


def mismatch(key, role, pair, facts):
    text = re.sub(r"[\W_]", "", pair.headline + pair.subtitle)
    if key in CONFLICTS and re.search(CONFLICTS[key], text):
        return "偏离商品品类"
    if key == "唇妆":
        if re.search(
            "持妆|持色|显白|不[粘沾]杯|不掉色|显色|滋润|雾面|哑光|水光|色号|提气色|不拔干|防水|遮盖|丝绒",
            text,
        ):
            return "妆效或规格未经证实"
        if any(re.search(term, text) and fact not in facts for term, fact in LIP_FACTS.items()):
            return "缺少本品实拍依据"
        if role == Kind.SCENE and not re.search("唇色|唇峰|膏体|唇角|试色|唇线", text):
            return "主图缺少选购或使用线索"
        if not re.search("唇|膏体|试色|管身|管盖|管口|膏面|斜切", text):
            return "缺少本品关联"
        if role == Kind.DETAIL and not re.search(
            "膏体|管身|管盖|管口|膏面|包装|切面|斜面|笔触|轮廓", text
        ):
            return "细节缺少实物指向"
    return ""


def review_print(plan, only=None):
    m = plan.marketing
    if not m or not m.editorial:
        return
    key = category(plan.profile)
    facts = set(m.selling.facts if m.selling else m.visual_facts)
    for shot in plan.shots:
        k = shot.kind
        if not shot.text or k in m.editorial.protected or (only and k != only):
            continue
        reason = mismatch(key, k, shot.text, facts)
        if not reason:
            continue
        m.rejections[reason] = m.rejections.get(reason, 0) + 1
        fallback = None
        if key == "唇妆":
            if k == Kind.SCENE:
                if "唇妆试色" in facts and plan.profile.color == "画面偏红":
                    fallback = ("红，落在唇间", "妆容收笔，先从唇峰勾起")
                else:
                    fallback = ("唇色定调", "妆容的最后一笔，留给双唇")
            if k == Kind.DETAIL and "膏体斜切面" in facts:
                fallback = ("唇峰，沿斜面落笔", "近看膏体切面与边缘的弧度")
            elif k == Kind.DETAIL and "膏体旁有涂抹色块" in facts:
                fallback = ("一笔，浓淡有迹", "顺着试色笔触，看到收尾处")
            elif k == Kind.DETAIL and "唇妆试色" in facts:
                fallback = ("唇色的深与浅", "细看试色边缘的轮廓")
        shot.text = (
            Copy(headline=fallback[0], subtitle=fallback[1] if shot.text.subtitle else "")
            if fallback
            else None
        )
        m.evidence[k] = "本品相关性复核" if fallback else "撤下未证实文案"
        m.editorial.anchors.pop(k, None)
