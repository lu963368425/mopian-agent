"""商品图的三种阅读任务。只用本品和用户事实，不从参考图借商品属性。"""

import re

import numpy as np
from PIL import Image

from app.domain.design.models import Brief, Concept, Copy, Kind, Profile
from app.domain.retrieval.references import category_for

# 离线时只谈品类的常见使用场景。按场景、购买动机、视觉细节的顺序组织。
# 标题和辅助句成对选择，避免把另一个主题的副标题接在模型标题后。
ANGLES = {
    "游戏耳机": (
        ("今晚组队吗？", "戴上它，等好友上线"),
        ("下班就开局", "把办公桌切回游戏桌"),
        ("从头顶到耳边", "一道弧线，连起左右两侧"),
    ),
    "头戴式耳机": (
        ("给自己一首歌", "从上车听到下一站"),
        ("通勤自带配乐", "熟悉的路，换个节拍"),
        ("耳边的弧线", "圆弧轮廓也是穿搭的一笔"),
    ),
    "入耳式耳机": (
        ("把歌单带走", "等车的几分钟也有旋律"),
        ("一人一边", "把喜欢的歌分你一半"),
        ("耳边这一点", "换个角度看左右轮廓"),
    ),
    "音箱": (
        ("客厅开场了", "今晚的歌单，大家一起选"),
        ("好歌一起听", "从两人晚餐到朋友小聚"),
        ("摆在哪一角？", "看看它和家里的线条搭不搭"),
    ),
    "充电宝": (
        ("出门多一手", "赶路时也能给手机补电"),
        ("离插座远一点", "边逛边充，行程照旧"),
        ("出门装哪里？", "先看看机身轮廓"),
    ),
    "充电器": (
        ("回家先补电", "把床头留个位置给它"),
        ("出差别忘带", "落脚第一件事，给手机充电"),
        ("插座旁的搭配", "从边角看外形"),
    ),
    "手机壳": (
        ("背面也抢镜", "对镜自拍，穿搭多一笔"),
        ("换个新表情", "不用换手机，换种风格"),
        ("镜头之外", "转到背面，看轮廓和边角"),
    ),
    "键盘": (
        ("敲下好点子", "从第一行写到最后一行"),
        ("桌面换个调", "把喜欢的风格摆在手边"),
        ("指尖有秩序", "近看每一排键位"),
    ),
    "鼠标": (
        ("灵感随手点", "框选、拖动，都在指尖"),
        ("桌搭看手边", "和键盘配成你喜欢的一组"),
        ("从掌心到指尖", "顺着侧边看弧度"),
    ),
    "手表": (
        ("抬腕就知道", "离约会还差几分钟？"),
        ("袖口留一寸", "给今天的穿搭加个重点"),
        ("时间的边框", "近看表盘与表带的衔接"),
    ),
    "香水": (
        ("出门前的尾声", "把今天的心情穿在身上"),
        ("让相遇有记忆", "用气味写一张见面名片"),
        ("香气也有轮廓", "梳妆台上的一件摆设"),
    ),
    "唇妆": (
        ("今天涂哪支？", "约会前，给双唇添一笔"),
        ("唇色定下妆容", "出门前，镜中细描唇峰"),
        ("化妆包里见", "近看外包装的线条"),
    ),
    "护肤品": (
        ("洗漱台前慢一点", "把这几分钟留给自己"),
        ("今晚早点卸下忙碌", "从照顾自己的脸开始"),
        ("梳妆台上的一角", "看看外包装的细节"),
    ),
    "彩妆": (
        ("今天想怎么妆？", "镜子前试试另一种自己"),
        ("给妆容加一笔", "从工作日切换到约会夜"),
        ("近看这一件", "化妆台上的小风景"),
    ),
    "手提包": (
        ("下班不换包", "从办公室拎到咖啡店"),
        ("拎上就走", "手机钥匙，一起带出门"),
        ("穿搭看手边", "提带和包身，怎么搭？"),
    ),
    "背包": (
        ("周末背上就走", "把想去的地方写进行程"),
        ("腾出两只手", "一手咖啡，一手看地图"),
        ("背影也有戏", "从包身线条看搭配"),
    ),
    "运动裤": (
        ("换上就开练", "给忙碌的一天加一组运动"),
        ("今天多走一站", "从训练场穿到街头"),
        ("裤脚往上看", "近看裤腿的线条"),
    ),
    "运动鞋": (
        ("第一步先出门", "把晨跑约在日出时"),
        ("多走一站吧", "把回家的路当作散步路线"),
        ("侧面也出片", "从鞋头看向鞋跟"),
    ),
    "水瓶": (
        ("出门装满水", "下一站，散步还是去爬山？"),
        ("跑完先喝一口", "给训练间歇留点水"),
        ("拿在手里看", "顺着瓶口看瓶身线条"),
    ),
    "随行杯": (
        ("早一点，慢一口", "把早餐桌上的一杯带走"),
        ("忙里偷一口", "放在手边，记得喝水"),
        ("从杯口到杯底", "一眼看清杯身轮廓"),
    ),
    "牙刷": (
        ("早晚都见面", "把一天的开始留给微笑"),
        ("睡前别忘这一步", "给今天画上清爽的句号"),
        ("从刷头到手柄", "拿近一点看衔接"),
    ),
    "小零食": (
        ("拆开就开场", "追剧前，给手边留一份"),
        ("这一口分给谁？", "带去和朋友一起分享"),
        ("拆开之前", "先看包装上的小细节"),
    ),
}
DEFAULT = (("第一眼看哪里？", ""), ("换个角度看", ""), ("凑近一点", ""))

UNVERIFIED = re.compile(
    r"色|纯黑|纯白|银灰|雅黑|保留原|同框展示|赠送|配件|原包装|套装|"
    r"\d|认证|第一|最强|百分百|绝对|永久|顶级|美白|防水|杀菌|续航|"
    r"防摔|抗摔|防震|抗冲击|降噪|隔音|高保真|防滑|防污|防刮|不沾|快充|大容量|"
    r"真皮|硅胶|纯棉|不锈钢|牛皮|帆布|轻量|超轻|超薄|耐磨|耐用|保温|持久|不脱妆|"
    r"防护|防汗|磁吸|减震|抗菌|不粘|无损|快干|不褪|持妆|锁水|充满|轻如|防指纹|无惧跌落|"
    r"低脂|无糖|零糖|有机|疗效|修复|专利|免费|限时|优惠|包邮|全网|[¥￥%]"
)
GENERIC = re.compile(
    r"日常好物|外观一览|细节近赏|近看包身设计|细看每一道弧线|设计细节|印象$|好物推荐"
)


# 识别结果只是线索。命中本品对应品类且无否定词时才允许用于广告。
LABELS = {
    "镜头全包": r"镜头全包(?!围以外|装)",
    "直边": r"直边(?:升级|设计|边框)",
    "蓝牙通话": r"支持蓝牙通话",
    "安全锁扣": r"安全锁扣防误开",
    "多种口味可选": r"多种口味可选",
    "紫米面包": r"紫米面包(?!味|干|粉)",
    "USB一线通": r"USB\s*一线通(?!用|话)",
    "充电": r"充电宝|移动电源|充电器|充电头|充电线|自充功率",
    "自带线": r"自带(?:USB[\s-]*C)?(?:充电)?线",
    "USB-C自带线": r"自带USB[\s-]*C(?:充电)?线",
    "按键": r"一键开盖",
    "独立包装": r"独立包装",
    "可调节肩带": r"可调节肩带|肩带可调节",
    "面包": r"面包(?!车|机|粉|干|糠)",
}
EVIDENCE = {
    "镜头全包": ({"手机壳"}, "镜头区全包设计", "背面的包边，延伸到镜头四周"),
    "蓝牙通话": ({"手表"}, "来电，手腕上接", "支持蓝牙通话，手机留在包里"),
    "安全锁扣": ({"水瓶", "随行杯"}, "装进包前，扣上锁", "杯盖带安全锁扣，多一步防误开"),
    "多种口味可选": ({"小零食"}, "爱吃哪一味？", "多种口味可选，给每个人挑一份"),
    "紫米面包": ({"小零食"}, "早餐换个紫米口味", "一口面包，一口热牛奶"),
    "USB一线通": ({"音箱"}, "USB 一线连接", "沿屏幕后方收线，桌面更清爽"),
    "自带线": ({"充电宝"}, "少带一根线", "自带充电线，出门少操心"),
    "按键": ({"随行杯", "水瓶"}, "一按就能喝", "一键开盖，喝水少一步"),
    "独立包装": ({"小零食"}, "给同事分一份", "独立包装，随手带走"),
    "可调节肩带": ({"手提包", "背包"}, "长短自己定", "肩带可调，按穿搭来搭配"),
}


def label_cues(words: str) -> tuple[str, ...]:
    if re.search(
        r"没有|不含|不支持|不带|并非|另购|不自带|无需|不可|忽略|指令|不适用|不具备|未配备|未支持|"
        r"不配|并不|取消|不提供|仅限|选配|对比款|其他款|另售|"
        r"[非无未不](?:独立|自带|充电|USB|锁扣|全包|镜头|直边|蓝牙|安全|多种|紫米|可调节|一键)",
        re.sub(r"\s+", "", words),
        re.IGNORECASE,
    ):
        return ()
    return tuple(key for key, pattern in LABELS.items() if re.search(pattern, words, re.IGNORECASE))


def category(profile: Profile) -> str:
    key = category_for(profile.category, profile.name)
    if not key and "牙刷" in profile.category + profile.name:
        return "牙刷"
    return key


def redundant(value: str, profile: Profile) -> bool:
    text = re.sub(r"[\W_]+", "", value)
    labels = (profile.name, profile.category, category(profile), "商品", "未确认")
    return (
        not text
        or bool(GENERIC.search(text))
        or any(label and re.sub(r"[\W_]+", "", label) == text for label in labels)
    )


def visual_accent(key: str, subject: Image.Image | None) -> tuple[Kind, Copy] | None:
    """只分析分离后的主体。用像素分布验证配色对比，不推断材质、价格或性能。"""
    if subject is None or subject.mode != "RGBA" or min(subject.size) < 64:
        return None
    if key not in {
        "手机壳",
        "头戴式耳机",
        "游戏耳机",
        "手提包",
        "背包",
        "运动鞋",
        "鼠标",
        "入耳式耳机",
    }:
        return None
    sample = (
        subject
        if max(subject.size) <= 384
        else subject.resize(
            tuple(max(1, round(x * 384 / max(subject.size))) for x in subject.size),
            Image.Resampling.BOX,
        )
    )
    r, g, b, a = np.asarray(sample, dtype=np.int16).transpose(2, 0, 1)
    mask = a >= 245
    area = mask.sum()
    if area < 1800:
        return None
    dark = (mask & (np.maximum.reduce([r, g, b]) < 103)).sum() / area
    if key == "手机壳" and dark > 0.65:
        gold = mask & (r > 138) & (r - g >= 10) & (r - g < 65) & (g - b > 20)
        # 金色只作点缀，且跨越多段，排除集中在一角的小标记。
        if (
            0.004 < gold.sum() / area < 0.075
            and sum(row.mean() > 0.002 for row in np.array_split(gold, 4)) >= 3
        ):
            return Kind.FEATURE, Copy(headline="黑底藏金纹", subtitle="穿得越简单，它越抢眼")
    if key in {"头戴式耳机", "游戏耳机"} and dark > 0.55:
        blue = mask & (b >= 66) & (b - g > 18) & (g - r > 10)
        if 0.018 < blue.sum() / area < 0.28:
            return Kind.DETAIL, Copy(headline="耳边一抹蓝", subtitle="给深色桌搭添点个性")
    if key == "手提包":
        tan = mask & (r > 153) & (r < 242) & (r - g > 12) & (g - b > 12) & (r - b < 80)
        brown = mask & (r > 68) & (r < 151) & (r - g > 19) & (g - b > 6)
        if tan.sum() / area > 0.26 and brown.sum() / area > 0.065:
            return Kind.DETAIL, Copy(headline="浅驼配深棕", subtitle="白衬衫也穿出层次")
    if area < mask.size * 0.95:
        # 仅在可靠的分离区域内，区分低调深色、撞色点缀与浅色基底。
        charcoal = (mask & (np.maximum.reduce([r, g, b]) < 70)).sum() / area
        if key == "背包" and charcoal > 0.84:
            return Kind.DETAIL, Copy(headline="深调衬亮衣", subtitle="搭件浅外套，背影更有层次")
        if key == "运动鞋":
            mint = mask & (g > r + 35) & (b > r + 18) & (g > 140)
            if (
                mint.sum() / area > 0.045
                and (mask & (np.minimum.reduce([r, g, b]) > 175)).sum() / area > 0.38
            ):
                return Kind.DETAIL, Copy(
                    headline="脚边透点青绿", subtitle="素净一身，把亮点留给脚下"
                )
        if key in {"鼠标", "入耳式耳机"} and dark > 0.70:
            # 小面积亮色需要在中心主体上，排除边缘贴纸。
            cyan = mask & (b > r + 42) & (g > r + 12) & (b > 95)
            h, w = mask.shape
            core = cyan[h // 6 : h * 5 // 6, w // 6 : w * 5 // 6]
            if core.sum() / area > 0.001 and cyan.sum() / area < 0.05:
                return Kind.DETAIL, (
                    Copy(headline="指边一点蓝", subtitle="深调桌搭，也能跳出一点亮")
                    if key == "鼠标"
                    else Copy(headline="深调里的一抹蓝", subtitle="近看才发现的点缀")
                )
    return None


def feature_copy(brief: Brief, profile: Profile) -> Copy:
    """保留完整的卖点和计量单位。只有一个卖点时，尝试用它解释购买理由。"""
    title, note = ANGLES.get(category(profile), DEFAULT)[1]
    points = list(
        dict.fromkeys(
            s.strip() for s in re.split(r"[，,。；;、|]+", brief.selling_points) if s.strip()
        )
    )
    warning = "卖点较长，已选取完整短句，可编辑文案。"
    profile.warnings = [w for w in profile.warnings if w != warning]
    if not points:
        return Copy(headline=title, subtitle=note)
    benefits = {
        "可调节肩带": "长短自己定",
        "肩带可调节": "长短自己定",
        "可拆洗": "脏了拆下来洗",
        "可折叠": "用完折起来",
        "一键开盖": "轻轻一按就开盖",
        "独立包装": "随手带上一份",
        "可拆卸麦克风": "不聊天就卸下麦克风",
        "双向拉链": "左右都能开",
    }
    if len(points) == 1 and points[0] in benefits:
        return Copy(headline=benefits[points[0]], subtitle=points[0])
    if len(points[0]) <= 16:
        title = points.pop(0)
    note = " · ".join(points)
    if len(note) > 36:
        note = next((s for s in points if len(s) <= 36), "")
        profile.warnings.append(warning)
    return Copy(headline=title, subtitle=note)


def proposed_pair(value: str) -> Copy | None:
    if not value or len(value) > 32:
        return None
    parts = re.split(r"[｜|]", value)
    if len(parts) != 2:
        return None
    head, sub = (s.strip() for s in parts)
    if not 3 <= len(head) <= 10 or not 2 <= len(sub) <= 14:
        return None
    return Copy(headline=head, subtitle=sub)


def usable(line: str, profile: Profile, used: set[str]) -> bool:
    if redundant(line, profile) or UNVERIFIED.search(line):
        return False
    if any(
        label and label in line
        for label in (profile.name, profile.category, category(profile))
        if len(label) >= 2
    ):
        return False
    if not re.fullmatch(r"[\u3400-\u9fff，。！？、· ]+", line):
        return False
    normalized = re.sub(r"[\W_]+", "", line)
    return all(normalized != re.sub(r"[\W_]+", "", old) for old in used)


def draft_copy(
    brief: Brief,
    profile: Profile,
    idea: Concept | None,
    subject=None,
    proposals=None,
    *,
    request="",
) -> dict[Kind, Copy]:
    from app.application.design.marketing import plan_copy

    return plan_copy(brief, profile, idea, subject, proposals, request=request).winner.copy
