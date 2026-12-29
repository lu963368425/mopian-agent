"""本品信息和场景假设分开传递。三种语气使用同一组事实，外部模型只接收受控的短语。"""

import re
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from app.application.design.copywriting import EVIDENCE
from app.application.evaluation.selling_review import supports
from app.domain.design.models import Copy

VOICES = ("产品说明", "日常对话", "设计叙事")
TONES = (
    "产品说明|理性专业|专业直述|专业风|参数风",
    "日常对话|口语化|朋友口吻|生活化|聊天感",
    "设计叙事|设计感文案|杂志风|画册风",
)


@dataclass(frozen=True)
class Angle:
    concern: str
    motive: str
    cues: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]


@cache
def playbook():
    path = Path(__file__).resolve().parents[3] / "knowledge/selling.toml"
    book = {}
    for fact, (concern, motive, tags, *voices) in tomllib.loads(path.read_text("utf8"))[
        "angles"
    ].items():
        pairs = []
        for _, line in zip(VOICES, voices, strict=True):
            title, note = line.split("｜")
            pairs.append((title, note))
        book[fact] = Angle(concern, motive, tuple(tags.split()), tuple(pairs))
    return book


def requested_voice(request):
    return next(
        (v for v, pattern in zip(VOICES, TONES, strict=True) if re.search(pattern, request)), ""
    )


def model_brief(facts, key, request):
    # 原始需求、竞品全文、OCR 全文以及品牌名都不进入创作模型。
    for fact in facts:
        if fact in EVIDENCE and key not in EVIDENCE[fact][0]:
            continue
        if angle := playbook().get(fact):
            return {
                "顾虑假设": angle.concern,
                "购买动机假设": angle.motive,
                "偏好语气": requested_voice(request),
            }
    return {}


def prioritize(facts, labels, request, titles):
    """比较同类标题对本品描述的覆盖。标题缺失不等于其他商品没有该特征。"""

    def rank(fact):
        count = sum(supports(s, fact) for s in titles)
        return fact in labels, fact in request, fact in playbook(), -count, len(fact)

    return sorted(dict.fromkeys(filter(None, facts)), key=rank, reverse=True)


def drafts(fact, facts, original, cases):
    """按特征而非 SKU 出稿。用同品类案例的写法决定候选切入点，不继承其原句或规格。"""
    angle = playbook()[fact]
    # 组合结构、纹理时保留全部已确认的特征，正文不擅自引入功能。
    if fact == "镜头全包" and "墨黑底细金纹" in facts:
        edge = "直边" if "直边" in original.subtitle else ""
        yield VOICES[0], Copy(headline="镜头区全包设计", subtitle=f"墨黑{edge}，细金纹勾出层次")
        yield VOICES[1], Copy(headline="镜头也有包边", subtitle=f"墨黑{edge}配金纹，镜头区全包")
        yield VOICES[2], Copy(headline="金纹划过墨黑", subtitle=f"{edge}轮廓，镜头区全包设计")
        return
    for name, (title, note) in zip(VOICES, angle.pairs, strict=True):
        yield name, Copy(headline=title, subtitle=note)

    # 在同一证据内尝试把生活场景和说明句重新配对。评审须再次检查组合后的完整性。
    if cases:
        context = set(cases[0].tags.split())
        if context.intersection(angle.cues):
            for i in (0, 1, 2):
                head, _ = angle.pairs[i]
                _, sub = angle.pairs[(i + 1) % 3]
                if not head.endswith("？") and supports(sub, fact) and not supports(head, fact):
                    yield VOICES[i], Copy(headline=head, subtitle=sub)


def purchase_pair(topic, fact, facts):
    """用评价中的选购动作组织主副句，卖点仍需与本品核对。"""
    if fact not in topic.facts:
        return
    if fact == "自带线" and "USB-C自带线" in facts:
        return Copy(headline="出门少带一根线", subtitle="自带 USB-C 充电线，装包少一件")
    pair = {
        "安全锁扣": ("放进包前，扣上它", "杯盖多一道安全锁扣，减少误开"),
        "唇妆试色": ("挑唇色，别只看膏体", "对照试色，再选深浅"),
        "浅色键帽粉橙配色": ("桌面配色有了重点", "浅色键帽间，粉与橙错落点缀"),
        "圆形耳塞": ("戴上耳饰再挑耳塞", "圆形耳塞，呼应耳饰的弧线"),
        "上肩效果": ("包底落在腰间哪儿？", "对照上肩效果，搭配外套看比例"),
        "宽松裤型": ("裤脚配哪双鞋？", "看宽松裤型在鞋面上的落点"),
        "蓝牙通话": ("来电，抬腕接听", "蓝牙通话，挤地铁不用翻包"),
        "猫耳轮廓": ("开播就有辨识度", "镜头里，猫耳轮廓勾出两只小尖角"),
        "多种口味可选": ("分零食，口味各自挑", "多种口味可选，同桌分享更合拍"),
        "浅粉外壳": ("出门记得拔哪只？", "共用插排，浅粉外壳一眼分清"),
        "长柄刷头": ("镜中看清落笔处", "长柄刷头，握位可往后移"),
        "USB一线通": ("桌面少绕一根线", "一根 USB 线，同时供电传音"),
    }.get(fact)
    if pair:
        return Copy(headline=pair[0], subtitle=pair[1])
