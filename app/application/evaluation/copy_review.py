"""成稿盲评。只接受三对文案及本品依据，不接收候选来源、模型自评、检索分和策划分。"""

import re
from dataclasses import dataclass

from app.domain.design.models import Kind

UNSUPPORTED = re.compile(
    r"抗震|耐摔|碎屏|跌落|不漏音|静音|零延迟|无延迟|隔绝|久戴|不夹|不压|防泼|抗水|防晒|防滑|"
    r"无线充|秒充|极速|无损|环绕声|立体声|重低音|省电|容量大|超能装|随便装|承重|耐脏|防盗|"
    r"真丝|皮革|纯天然|不掉色|不拔干|不晕染|显瘦|收腹|透气|减脂|饱腹|不长胖|有机|零添加|"
    r"百分之|一整天不|终身|保证|全场|折扣|领券|买一送|好评率|回购率|包退|销量|赠送"
)
COMPONENTS = {
    "猫耳": "猫耳",
    "蝴蝶结": "蝴蝶结",
    "麦杆": "麦杆",
    "圆环": "圆环",
    "金纹": "金色纹理",
    "带扣": "带扣",
    "拉链": "拉链",
    "分层": "分层",
    "卡槽": "卡槽",
    "支架": "支架",
    "可拆": "可拆",
    "独立袋": "独立包装",
    "吸管": "吸管",
    "双口": "双口",
    "插头折叠": "可折叠",
    "自带线": "自带线",
    "背带可调": "可调节肩带",
    "侧袋": "侧袋",
    "口袋收纳": "口袋",
}
EMPTY = re.compile(
    r"品质生活|细节近赏|爱不释手|日常好物|为你而生|美好生活|懂你的|自有格调|品质之选|风格由你|好物推荐"
)
BENEFIT = re.compile(
    r"少|省|不用|不必|带|轮流|留给|腾出|拎|背|搭|衬|放|挑|换|收|拿|记得|提醒|边|不用|分|装|一起|只需|转|接|提|试|开口|听|扫|走|找|赶|看|掏"
)
PLACE = re.compile(
    r"下班|早|夜|晚|今天|明天|地铁|车|路|床|桌|手|进站|办公室|行李|出门|开局|开麦|朋友|周末|通勤|出差|镜|跑|拍|穿|歌|开门|门口|队友|工位|餐|咖啡|游戏|开会|上课|酒店|快门|聚会|放学|早晨|上班"
)
FOCUS = re.compile(
    r"耳|柄|键|格|口|带|角|镜头|瓶|肩|圈|纹|袖|线|边|弧|侧|底|盘|刷|开关|裤|鞋|腕|嘴|屏|扣|背面|配色|外套|包装|指针|领|盒|管|盖|表面|罐|轮廓"
)


def compact(s):
    return re.sub(r"[\W_]+", "", s)


@dataclass(frozen=True)
class Verdict:
    scores: dict[str, int]
    reason: str = ""

    @property
    def score(self):
        return sum(self.scores.values())


def review_copy(copy, locks, cues=(), forbidden=()):
    """先作风险否决，再评使用时刻、收益、特写和重复表达。用户锁定的原话不重写。"""
    proof = " ".join(cues)
    if any(copy.get(k) != v for k, v in locks.items()):
        return Verdict({}, "偏离本品依据")
    seen = set()
    cost = 0
    for k, pair in copy.items():
        text = compact(pair.headline + pair.subtitle)
        if k not in locks:
            if UNSUPPORTED.search(text) or any(
                term in text and clue not in proof for term, clue in COMPONENTS.items()
            ):
                return Verdict({}, "缺少本品依据")
            if any(term in text for term in forbidden):
                return Verdict({}, "违反用户要求")
            if EMPTY.search(text):
                return Verdict({}, "空泛套话")
        for line in (pair.headline, pair.subtitle):
            value = compact(line)
            if not value:
                continue
            if value in seen:
                cost += 6
            seen.add(value)
    scene, feature, detail = (copy[k] for k in (Kind.SCENE, Kind.FEATURE, Kind.DETAIL))

    def contains(pattern, pair):
        return bool(pattern.search(pair.headline + pair.subtitle))

    # 一组文案中的反复道具会挤占卖点。术语如“肩带”属于必要事实，不在这里扣分。
    scenes = [p.headline + p.subtitle for p in copy.values()]
    for prop in (
        "咖啡",
        "开局",
        "副歌",
        "花店",
        "歌单",
        "地铁",
        "工位",
        "放下",
        "吃饭",
        "合照",
        "自拍",
        "约会",
        "早班车",
        "来一口",
        "装满水",
    ):
        if sum(prop in text for text in scenes) > 1:
            cost += 4
    return Verdict(
        {
            "具体时刻": 3 * int(contains(PLACE, scene)),
            "说明好处": 4 * int(contains(BENEFIT, feature)),
            "有特写对象": 3 * int(contains(FOCUS, detail)),
            "主副句分工": sum(
                bool(p.subtitle) and compact(p.headline) not in compact(p.subtitle)
                for p in copy.values()
            ),
            "本品线索": 5 * int(bool(anchor_for(feature, cues))) + 2 * int(Kind.FEATURE in locks),
            "重复用语": -cost,
        }
    )


# 同一卖点必须能反查到本品的外观或包装线索。每组表达式均要命中，不能只命中“手、背、看”。
MARKERS = {
    "黑色鼠身蓝色点缀": ("黑色鼠身", "蓝"),
    "墨黑底细金纹": ("黑", "金纹|金色纹路|金色细纹"),
    "深灰包面双侧红线": ("深灰|炭灰", "两笔红|红线|点红"),
    "深色包面": ("深色", "包面|包身"),
    "银灰指针表盘": ("银灰", "指针"),
    "浅色键帽粉橙配色": ("键帽", "粉", "橙"),
    "浅色键帽": ("浅色|浅调", "键帽"),
    "莓紫渐变瓶身": ("莓紫", "渐变|渐淡|淡至"),
    "深色横向箱体": ("横向|横置", "箱体"),
    "深色配蓝": ("深色", "蓝"),
    "浅色鞋身青绿拼色": ("青绿", "鞋身"),
    "金色纹理": ("金纹|金色纹路|金色细纹",),
    "明亮键位": ("亮", "键位|键帽"),
    "指针表盘": ("指针|时针|分针", "表盘|盘面"),
    "上肩效果": ("上肩|肩背", "提带|包身|长度"),
    "圆形耳塞": ("圆形|圆润", "耳塞"),
    "深调头梁": ("深色|深调", "头梁"),
    "浅色鞋底": ("浅色|浅底", "鞋底|浅底"),
    "外侧带子": ("带子|带身", "包面|外侧"),
    "圆形表面": ("圆形", "表盘|表面"),
    "撞色鞋身": ("撞色", "鞋身"),
    "撞色耳罩": ("撞色", "耳罩"),
    "贴身裤型": ("贴身", "裤"),
    "宽松裤型": ("宽松", "裤"),
    "开罐形态": ("开罐|罐口",),
    "两侧握柄": ("两侧|双侧", "握柄"),
    "礼盒外观": ("礼盒",),
    "猫耳轮廓": ("猫耳",),
    "伸出的麦杆": ("麦杆",),
    "长柄刷头": ("长柄", "刷"),
    "耳柄轮廓": ("耳柄",),
    "唇妆试色": ("试色", "唇"),
    "分格彩盘": ("分格", "色"),
    "上方线缆": ("线缆",),
    "背面圆环": ("圆环",),
}


def anchor_for(pair, facts):
    if not pair:
        return ""
    value = compact(pair.headline + " " + pair.subtitle)
    for cue in facts:
        if cue and all(re.search(term, value) for term in MARKERS.get(cue, (re.escape(cue),))):
            return cue
    return ""
