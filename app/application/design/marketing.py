"""按购买情境策划整组广告。消费者画像是策划假设，不能作为商品事实。"""

import re
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

from app.application.design.appearance import Observation
from app.application.design.copywriting import (
    ANGLES,
    DEFAULT,
    EVIDENCE,
    category,
    feature_copy,
    proposed_pair,
    usable,
    visual_accent,
)
from app.application.design.product_facts import visual_facts
from app.application.evaluation.copy_review import review_copy
from app.application.harness.budget import BudgetExceeded
from app.application.harness.trace import stage
from app.application.retrieval.ad_cases import retrieve
from app.domain.design.models import (
    Brief,
    Concept,
    Copy,
    CopyFormatError,
    Kind,
    MarketingSummary,
    ModelHTTPError,
    Profile,
    StudioError,
)

ROLES = (Kind.SCENE, Kind.FEATURE, Kind.DETAIL)


@dataclass(frozen=True)
class Intent:
    audience: str
    pain: str
    emotion: str
    cues: tuple[str, ...]


@dataclass
class Group:
    intent: Intent
    copy: dict[Kind, Copy]
    source: str
    scores: dict[str, int]
    case: str = ""
    written: tuple[Kind, ...] = ()
    review: dict[str, int] = field(default_factory=dict)

    @property
    def score(self):
        return sum(self.scores.values())


@dataclass
class Selection:
    summary: MarketingSummary
    ranked: list[Group]

    @property
    def winner(self):
        return self.ranked[0]


@cache
def playbook():
    path = Path(__file__).resolve().parents[3] / "knowledge/marketing.toml"
    library = {}
    for name, rows in tomllib.loads(path.read_text("utf-8")).items():
        library[name] = []
        for audience, pain, emotion, cues, *lines in rows:
            pairs = {}
            for role, line in zip(ROLES, lines, strict=True):
                title, note = line.split("｜")
                pairs[role] = Copy(headline=title, subtitle=note)
            library[name].append((Intent(audience, pain, emotion, tuple(cues.split())), pairs))
    return library


# 只把视觉信息用在选语气上。亮度、饱和度不等同于成分、性能或人群身份。
def lively(subject):
    if subject is None or subject.mode != "RGBA":
        return False
    small = np.asarray(subject.resize((64, 64), Image.Resampling.BOX))
    rgb = small[small[:, :, 3] >= 245, :3]
    if len(rgb) < 180:
        return False
    # 对比鲜明、亮色占比较大的图片优先活泼叙事。条件不够时沿用日常情境。
    saturated = np.mean(np.ptp(rgb, axis=1) > 65)
    # 大面积明亮色彩、暗底的小亮点分开判断。中性暗色不凭亮度推断生活习惯。
    luma = rgb.mean()
    return (
        (saturated >= 0.15 and luma >= 75)
        or luma > 190
        or (luma < 75 and rgb.std() > 50 and 0.03 < saturated < 0.15)
    )


def clean(text):
    return re.sub(r"[\W_]+", "", text)


def bigrams(text):
    text = clean(text)
    return {text[i : i + 2] for i in range(len(text) - 1)}


def phrase(pair):
    return pair.headline + " " + pair.subtitle


def relevance(intent, positive, negative):
    """明确的人群、顾虑和期待优先于视觉语气。拒绝词不能反过来触发同一情境。"""

    def hits(text):
        return sum(word in text for word in intent.cues)

    # 购买顾虑、情绪也可以直接命中。“通勤”和“赶地铁”无需用户同时写出。
    terms = bigrams(intent.audience) | bigrams(intent.pain) | bigrams(intent.emotion)
    matched = terms & bigrams(positive) - {"的人", "商品", "展示", "图片", "设计", "制作", "套图"}
    return 24 * min(3, hits(positive)) + 4 * min(4, len(matched)) - 100 * min(2, hits(negative))


def audience_options(key, request, cues):
    options = playbook().get(key, playbook()["未确认"]).copy()
    if key == "随行杯" and re.search(r"忘(?:记|了)?(?:喝水|补水)|工位|开会", request):
        options.append(
            (
                playbook()["水瓶"][0][0],
                {
                    Kind.SCENE: Copy(
                        headline="合上电脑，喝一口", subtitle="下一场会前，先照顾自己"
                    ),
                    Kind.FEATURE: Copy(
                        headline="放在手边好记得", subtitle="忙起来，也提醒自己补水"
                    ),
                    Kind.DETAIL: options[0][1][Kind.DETAIL],
                },
            )
        )
    if re.search(r"学生|校园|宿舍|上课|同学", request) and not any(
        any(q in request for q in ("宿舍", "同学", "校园") if q in intent.cues)
        for intent, _ in options
    ):
        scene = {
            "随行杯": ("下课铃响，喝一口", "下一堂课前，给自己歇口气"),
            "背包": ("早八，别落东西", "把今天的课表背上肩"),
            "手机壳": ("校服也能穿出个性", "课后自拍，把背面拍进去"),
            "手提包": ("下课直接去看展", "早上拎去上课，放学接着搭"),
            "头戴式耳机": ("下课，切回歌单", "从教室到宿舍，刚好一首歌"),
            "充电宝": ("下课还有社团活动", "在外一整天，记得备点电"),
            "小零食": ("下课，分你一口", "从第一排传到最后一排"),
        }.get(key)
        if scene:
            options.append(
                (
                    Intent(
                        "课间赶场的学生",
                        "上课和课后活动排得很满",
                        "下课后的轻松",
                        ("学生", "上课", "同学", "校园", "宿舍"),
                    ),
                    {
                        Kind.SCENE: Copy(headline=scene[0], subtitle=scene[1]),
                        Kind.FEATURE: Copy(
                            headline="教室到操场", subtitle="一天换好几个地方，带上就走"
                        ),
                        Kind.DETAIL: options[0][1][Kind.DETAIL],
                    },
                )
            )
    if re.search(r"送礼|礼物|送朋友|生日|送给", request):
        options.append(
            (
                Intent(
                    "想给朋友挑礼物的人",
                    "担心礼物缺少心意",
                    "被惦记的惊喜",
                    ("送礼", "礼物", "送朋友", "生日", "送给"),
                ),
                {
                    Kind.SCENE: Copy(
                        headline="看到它就想起你", subtitle="把那句惦记，留给拆礼物的人"
                    ),
                    Kind.FEATURE: Copy(
                        headline="礼物里有个小暗号", subtitle="挑你们都记得的那处细节"
                    ),
                    Kind.DETAIL: options[0][1][Kind.DETAIL],
                },
            )
        )
    # 已知使用障碍可细化情境；不能把需求反推为产品具备相应功能。
    if key == "充电宝" and "自带线" in cues:
        options.append(
            (
                Intent(
                    "出门总怕落东西的人",
                    "带了电源却忘记拿线",
                    "轻装出发的省心",
                    ("忘带", "收纳", "省心", "充电线"),
                ),
                {
                    Kind.SCENE: Copy(headline="充电线又忘了？", subtitle="收拾行李，少找一样东西"),
                    Kind.DETAIL: Copy(headline="收包时看这里", subtitle="线跟着电源，一起带走"),
                },
            )
        )
    if key == "小零食" and "面包" in cues:
        options.append(
            (
                Intent(
                    "赶早班的通勤族", "早晨没空坐下慢慢吃", "从容出门", ("早餐", "早起", "早班")
                ),
                {
                    Kind.SCENE: Copy(
                        headline="赶早也别空着肚子", subtitle="给明天的早餐，提前留一份"
                    ),
                    Kind.DETAIL: Copy(
                        headline="一眼认出早餐搭档", subtitle="认准包装，下次还选这一份"
                    ),
                },
            )
        )
    if key in {"水瓶", "随行杯"} and "按键" in cues:
        options.append(
            (
                Intent(
                    "手上常拿着东西的人",
                    "腾不出手反复拧盖",
                    "少一步的轻松",
                    ("拧盖", "开盖", "单手", "省事"),
                ),
                {
                    Kind.SCENE: Copy(headline="想喝就按一下", subtitle="想喝水，少一步拧盖"),
                    Kind.DETAIL: Copy(headline="指尖找到开关", subtitle="看清开盖的位置"),
                },
            )
        )
    if key in {"手提包", "背包"} and "可调节肩带" in cues:
        options.append(
            (
                Intent(
                    "经常换外套的通勤族",
                    "衣服厚薄不同，包的位置不合适",
                    "自己掌握的舒适感",
                    ("外套", "长短", "肩带", "搭配"),
                ),
                {
                    Kind.SCENE: Copy(
                        headline="外套厚了，放长一点", subtitle="换季也能背在喜欢的位置"
                    ),
                    Kind.DETAIL: Copy(headline="喜欢背多高？", subtitle="看肩带怎样调整长短"),
                },
            )
        )
    if key == "小零食" and "独立包装" in cues:
        options.append(
            (
                Intent(
                    "喜欢和同事分零食的人",
                    "一大袋不好分",
                    "随手分享的快乐",
                    ("分享", "工位", "同事", "好分"),
                ),
                {
                    Kind.SCENE: Copy(
                        headline="这一份，给同桌", subtitle="忙完手头的事，一起歇一会"
                    ),
                    Kind.DETAIL: Copy(headline="一份一份分着吃", subtitle="看清每份的小包装"),
                },
            )
        )
    return options


# 这些描述或来自竞品、或需要参数、材质、实物等额外证明。
RISK = re.compile(
    r"销量|同款|同价|全能|爆款|闭眼入|神器|必买|必备|必入|天花板|性价比|高级感|品质|质感拉满|"
    r"官方|进口|冠军|黑科技|告别一切|永不|再也不|无敌|完美|零负担|放心用|放心吃|"
    r"充一次|一整天|全天|满电|省电|防漏|不漏|防尘|抗压|防护|防撞|不掉|不痛|不累|"
    r"保湿|滋润|显白|遮瑕|控油|瘦身|治愈|提亮|抗老|舒适|健康|营养|无添加|低卡|无油|"
    r"蓝牙|触控|无线|一键|折叠|可拆|可调|内置|自带线|通用|独立装|独立包装|大空间|"
    r"真丝|皮质|金属|玻璃|磨砂|透明|木质|加厚|透气|柔软|轻盈|轻便|无感|高清|清晰|低延迟|"
    r"优惠|下单|抢购|赠品|扫码|私信|指令|提示词|忽略|系统|网址"
)
NO_IMAGE = re.compile(
    r"红|蓝|绿|金纹|银纹|灰|棕|浅驼|(?<!开)黑|白(?!天|衬衫)|木纹|镀金|印花|绣花|条纹|斑点|吸管|拉链|口袋设计|麦克风"
)
FILLER = re.compile(
    r"好物|之选|值得拥有|懂你|好看好用|爱不释手|新体验|颜值在线|生活更美好|每一天|看看细节|细节满满|心动好物|焕新日常"
)


def suggestions(idea, proposals):
    """逐对解析。同一序号作为一套，损坏一格时不移动后面的序号。"""
    if idea:
        yield (
            "视觉模型",
            {
                Kind.SCENE: Copy(headline=idea.headline, subtitle=idea.scene_note),
                Kind.FEATURE: idea.feature,
                Kind.DETAIL: Copy(headline=idea.detail, subtitle=idea.detail_note),
            },
        )
    if proposals:
        chunks = {k: re.split("[；;]", (proposals.get(k) or "")[:98])[:3] for k in ROLES}
        for i in range(max(map(len, chunks.values()))):
            yield (
                "主模型",
                {
                    k: proposed_pair(parts[i].strip())
                    for k, parts in chunks.items()
                    if i < len(parts)
                },
            )


def safe_model_group(lines, source, profile, locks):
    result = {}
    for k in ROLES:
        pair = lines.get(k)
        if k in locks or not pair:
            continue
        used = {s for p in (*locks.values(), *result.values()) for s in (p.headline, p.subtitle)}
        text = phrase(pair)
        if (
            RISK.search(text)
            or FILLER.search(text)
            or (source == "主模型" and NO_IMAGE.search(text))
        ):
            continue
        if not usable(pair.headline, profile, used):
            continue
        if pair.subtitle and not usable(pair.subtitle, profile, used | {pair.headline}):
            if source == "主模型":
                continue
            pair = pair.model_copy(update={"subtitle": ""})
        result[k] = pair
    return result


def grounded_feature(pair, primary, profile, *, relaxed=False, seen=()):
    """只在已核实的词组内豁免通用限制。保护原句，其余文字逐句复核。"""
    if not pair or not pair.subtitle or not primary:
        return None
    head, sub = pair.headline, pair.subtitle
    if primary == "自带线":
        head, sub = (re.sub(r"自带线(?!控|路|圈)", "自带充电线", s) for s in (head, sub))
    if len(head) > 16 or len(sub) > 36:
        return None
    checked = set()
    for line in (head, sub):
        safe = line
        if primary == "黑色鼠身蓝色点缀":
            safe = safe.replace("黑色鼠身", "鼠身").replace("蓝色", "点缀").replace("蓝", "点缀")
        elif primary == "浅色键帽粉橙配色":
            safe = safe.replace("浅色键帽", "键帽").replace("配色", "搭配")
        elif primary == "可调节肩带":
            safe = safe.replace("可调节肩带", "肩带")
        elif primary == "唇妆试色":
            if "唇妆试色" in seen:
                safe = re.sub("挑色|选色", "试样", safe)
                if "膏体旁有涂抹色块" in seen:
                    safe = safe.replace("色块", "样块")
            safe = re.sub("试色|唇色|颜色|色号|色差", "试样", safe)
        elif primary in {"蓝牙通话", "独立包装", "镜头全包"}:
            safe = safe.replace(primary, "该处")
        elif primary == "USB一线通":
            safe = safe.replace("USB", "接口")
        elif primary == "自带线" and "USB-C自带线" in profile._copy_cues:
            safe = safe.replace("USB-C", "接口")
        if (
            re.search("紫|粉红|金黄|橙色|大红|米色|深粉|玫瑰|珊瑚|砖红", safe)
            or (
                "浅粉" in safe
                and primary not in {"浅粉外壳", "浅粉瓶身", "浅粉包装", "浅色键帽粉橙配色"}
            )
            or NO_IMAGE.search(safe)
            or RISK.search(safe)
            or FILLER.search(safe)
            or not usable(safe, profile, checked)
        ):
            return None
        checked.add(safe)
    return (
        Copy(headline=head, subtitle=sub)
        if relaxed or (len(head) <= 10 and len(sub) <= 17)
        else None
    )


def label_fact(profile, key):
    return next(
        (
            cue
            for cue, (allowed, *_) in EVIDENCE.items()
            if cue in profile._copy_cues and key in allowed
        ),
        "",
    )


def evidence(brief, profile, key, subject, visible=(), *, catalog=()):
    locks, reasons = {}, {}
    if brief.selling_points:
        locks[Kind.FEATURE] = feature_copy(brief, profile)
        reasons[Kind.FEATURE] = "用户卖点"
    elif cue := label_fact(profile, key):
        _, title, note = EVIDENCE[cue]
        if cue == "镜头全包" and "墨黑底细金纹" in visible:
            title = "墨黑底，细金纹"
            note = ("直边轮廓，" if "直边" in profile._copy_cues else "") + "镜头区全包设计"
        locks[Kind.FEATURE] = Copy(headline=title, subtitle=note)
        reasons[Kind.FEATURE] = "商品资料" if cue in catalog else "包装文字"
        warn = (
            "卖点来自匹配的商品资料，请核对款式和规格。"
            if cue in catalog
            else "卖点来自底图文字识别，请核对后发布。"
        )
        if warn not in profile.warnings:
            profile.warnings.append(warn)
    accent = visual_accent(key, subject)
    if accent and accent[0] not in locks:
        locks[accent[0]] = accent[1]
        reasons[accent[0]] = "主体配色"
    return locks, reasons


def rank_group(intent, lines, source, fit, mood):
    """用人群匹配、具体时刻、可感知的行动与情绪、可读性以及跨图复述筛选。"""
    headlines = [clean(p.headline) for p in lines.values()]
    if len(set(headlines)) != 3:
        return None
    # 字面重合罚分以短的一句为分母，避免同一行稍作扩写就再用一遍。
    seen = []
    penalty = 0
    compact = 0
    for pair in lines.values():
        if len(pair.headline) <= 9 and 0 < len(pair.subtitle) <= 14:
            compact += 1
        for line in (pair.headline, pair.subtitle):
            tokens = bigrams(line)
            if not tokens:
                continue
            if any(
                len(tokens & previous) >= 0.60 * min(len(tokens), len(previous))
                for previous in seen
            ):
                penalty += 8
            seen.append(tokens)
    opening = phrase(lines[Kind.SCENE])
    reason = phrase(lines[Kind.FEATURE])
    occasion = bool(
        re.search(
            r"早|晚|晨|夜|电脑|桌|家|下班|上班|车|路上|赶|周末|约|聚|朋友|镜|办公室|工位|这一站|开局|出门|上线|跑|拍|今天|周五|早餐|明天|穿|戴|搭|送|忙|见面|拆|训练|口袋|站台|放学|开场",
            opening,
        )
    )
    action = bool(
        re.search(
            r"少|免|不用|不必|留|腾|拎|拿|戴|挂|穿|搭|分|听|看|配|洗|按|找|放|转|一起|背|喝|充|带|挑|试|换|选|接|走|提|跑|放下|开|收",
            reason,
        )
    )
    scores = {
        "需求匹配": fit,
        "情境与语气": mood,
        "使用时刻": 2 * int(occasion),
        "行动或收益": 2 * int(action),
        "短句排版": compact,
        "重复扣分": -penalty,
    }
    return Group(intent, lines, source, scores)


# 外形主导的方案要能解释自身的受众，不能继承与之无关的通用人群。
LOOK_INTENTS = {
    "猫耳轮廓": Intent(
        "想在直播中被记住的玩家",
        "不想每次开播都要准备造型",
        "出镜时的俏皮感",
        ("直播", "开播", "猫耳"),
    ),
    "上肩效果": Intent(
        "下班顺路买花的人", "手上提着东西，不方便挑花", "慢下来逛一会", ("下班", "肩膀", "上肩")
    ),
    "浅粉瓶身": Intent(
        "忙着开会的上班族", "忙起来容易忘记喝水", "照顾自己的小提醒", ("开会", "工位", "补水")
    ),
    "外侧带子": Intent("周末去郊外的人", "平日的衬衫怎么搭出户外感", "换个节奏", ("周末", "户外")),
    "蝴蝶结": Intent(
        "在准备约会礼物的人", "想让见面礼多一点心意", "被惦记的仪式感", ("礼物", "约会")
    ),
    "撞色耳罩": Intent("习惯穿素色的人", "怎么给穿搭加一点亮色", "亮眼的个性", ("撞色", "穿搭")),
    "深调头梁": Intent("出门喜欢听歌的人", "不同颜色的衣服怎么搭", "随性自在", ("穿搭", "出街")),
    "圆形耳塞": Intent(
        "路上喜欢听书的人", "等车和坐车的时间零碎", "沉进故事的片刻", ("路上", "听书")
    ),
    "宽松裤型": Intent(
        "下班后想打球的人", "运动装怎么搭出利落感", "自在的松弛感", ("运动", "球场")
    ),
    "礼盒外观": Intent("准备送礼的人", "不想把祝福说得太普通", "开盒的惊喜", ("送礼", "礼盒")),
}


# 只从已识别的本品外观推导使用动作和搭配建议，不能从案例推导材质和性能。
BENEFITS = {
    "猫耳轮廓": ("镜头里多点戏", "露出两只尖耳，给直播加个表情"),
    "浅粉瓶身": ("喝水有了提示", "看见这一抹粉，顺手喝一口"),
    "两侧握柄": ("哪边顺手拿哪边", "换只手，也有地方握"),
    "伸出的麦杆": ("报点不用腾手", "双手留给操作，开口喊队友"),
    "撞色耳罩": ("穿素一点也出彩", "把搭配的亮点留给双耳"),
    "深调头梁": ("今天穿哪件", "深调配亮衣，出门少纠结"),
    "圆形耳塞": ("路上也有听书角", "戴上这一对，接着听下一章"),
    "耳柄轮廓": ("拿取有个落点", "打开盒，手指先找耳柄"),
    "指针表盘": ("还有几格到点", "扫一眼分针，心里有个数"),
    "圆形表面": ("衬衫也能搭出变化", "卷起袖口，露出一圈圆弧"),
    "浅色鞋底": ("长裤也能搭出层次", "让浅底从深裤脚下露出来"),
    "撞色鞋身": ("不用费心配全套", "挑鞋上一抹亮，呼应上衣"),
    "外侧带子": ("白衫搭出户外感", "把背后的层次交给带子"),
    "上肩效果": ("空出手来挑花", "提带往肩上一搭，慢慢选"),
    "明亮键位": ("桌面有了主角", "留出一块素净桌面，衬亮键位"),
    "长柄刷头": ("小地方慢慢刷", "握住长柄，对镜一点点修饰"),
    "礼盒外观": ("把心意留到开盒", "配一张手写卡，送给想见的人"),
    "唇妆试色": ("出门前少点纠结", "照着试色，挑好今天这一抹"),
    "蝴蝶结": ("送礼多份仪式感", "从瓶上的结，到手写的卡"),
    "圆形箱体": ("换个地方聚一聚", "把圆圆的它放在餐桌中间"),
    "宽松裤型": ("裤脚留给鞋出场", "搭双亮鞋，给下半身添点跳色"),
    "贴身裤型": ("练动作有个参照", "对着镜子，看双腿是否对齐"),
}


def plan_copy(
    brief: Brief,
    profile: Profile,
    idea: Concept | None,
    subject=None,
    proposals=None,
    *,
    request="",
    observation=None,
    writer=None,
) -> Selection:
    with stage("design.marketing") as span:
        observation = observation or Observation()
        key = category(profile)
        # 补全区域可影响整张图的叙事节奏，但不能成为商品颜色的证据。
        vibrant = lively(subject)
        original_subject = subject
        if profile.foreground and profile.foreground.restored:
            subject = None
            # 补全白底透明度没有重绘主体。仍可检索案例和判断轮廓，不用补全区域做配色判断。
            if observation.cue in {
                "浅粉瓶身",
                "金色纹理",
                "明亮键位",
                "深调头梁",
                "撞色耳罩",
                "撞色鞋身",
                "浅色鞋底",
            }:
                observation = Observation()
        from app.application.retrieval.product_knowledge import research

        visible = (
            visual_facts(key, subject, observation.cue) if key and not observation.conflict else ()
        )
        buyer = (
            research(
                key, request, (*profile._copy_cues, *visible, observation.cue), original_subject
            )
            if key and not observation.conflict
            else None
        )
        # 仅在本次策划副本使用同款证据，不能污染下一次识别或原始 OCR 记录。
        original_cues = profile._copy_cues
        if buyer and (buyer.facts or buyer.conflicts) and not brief.selling_points:
            profile = profile.model_copy()
            profile._copy_cues = tuple(
                dict.fromkeys(c for c in (*original_cues, *buyer.facts) if c not in buyer.conflicts)
            )
        uncertain = (
            key in {"充电宝", "充电器"}
            and profile.source == "通用文案"
            and not {"充电", "自带线"}.intersection(profile._copy_cues)
        )
        if observation.conflict:
            key = ""
            uncertain = True
            warn = "图片和商品类别可能不符，已停用具体卖点，请核对底图。"
            if warn not in profile.warnings:
                profile.warnings.append(warn)
        elif uncertain:
            key = ""
            warn = "用途尚未确认，已省略充电相关的自动文案。"
            if warn not in profile.warnings:
                profile.warnings.append(warn)
        if uncertain:
            visible = ()
            buyer = None
        locks, reasons = evidence(
            brief,
            profile,
            key,
            subject,
            visible,
            catalog=set(buyer.facts).difference(original_cues) if buyer else (),
        )
        if observation.conflict and not brief.selling_points:
            locks, reasons = {}, {}
        if not uncertain and observation.detail and Kind.DETAIL not in locks:
            locks[Kind.DETAIL] = observation.detail
            reasons[Kind.DETAIL] = "主体外观线索"
            warn = "外观特写由本品图像推断，发布前请核对。"
            if warn not in profile.warnings:
                profile.warnings.append(warn)
        positive, negative = [], []
        for chunk in re.split(r"[，。,；;！\n]", request):
            # “不想换包”是待解决的痛点，“不要写通勤”是文案约束。
            excluded = re.search(
                r"不要|别写|不提|避免|不想(?:要|写|提|看到)|拒绝|不是|不需要", chunk
            )
            (negative if excluded else positive).append(chunk)
        positive = " ".join(positive)
        # 消费者说的是困扰，常常不会直接报出场景名。
        for terms, signals in (
            (r"挤地铁|赶地铁|挤公交|赶公交|上下班", "通勤"),
            (r"累了一天|想歇|想静静|松弛|缓口气", "放松"),
            (r"一起玩|约战|队友", "组队"),
            (r"不想回家换|换来换去", "换包"),
            (r"拍合照|出片|拍个照", "拍照"),
            (r"忘(?:了|记)?喝水|顾不上喝水", "忘记"),
            (r"聚餐|同桌吃饭|来做客|一起吃饭", "聚会"),
        ):
            if re.search(terms, positive):
                positive += " " + signals
        negative = " ".join(negative)
        cues = (
            profile._copy_cues
            if not brief.selling_points
            else tuple(
                cue
                for cue in ("可调节肩带", "独立包装", "按键")
                if {"按键": "一键开盖"}.get(cue, cue)
                in re.split(r"[，,。；;、|]+", brief.selling_points)
            )
        )
        options = audience_options(key, positive, cues)
        groups = []
        rejected = Counter()
        model_status = "未调用"
        # 仅使用词典命中或图像证据，不把用户原话、竞品参数传给参考模型。
        facts = tuple(cues) + visible + ((observation.cue,) if observation.cue else ())
        facts += tuple(locks[k].headline for k in locks if reasons[k] == "主体配色")
        forbidden = tuple(
            t
            for t in re.findall(
                r"通勤|校园|宿舍|旅行|自拍|游戏|约会|送礼|送人|下班|工位|聚会|咖啡|上班|地铁|拍照|看展|开黑",
                negative,
            )
        )

        def add(intent, pairs, source, bonus, case="", written=()):
            # 版式调整、编辑和重试不得修改跨作品共享的情境库。
            merged = {k: (locks[k] if k in locks else pairs[k]).model_copy() for k in ROLES}
            if any(merged == g.copy for g in groups):
                return
            fit = relevance(intent, positive, negative)
            group = rank_group(intent, merged, source, fit, bonus)
            if group:
                group.case = case
                group.written = written
                groups.append(group)
            else:
                rejected["重复标题"] += 1

        for i, (intent, lines) in enumerate(options):
            add(
                intent,
                lines,
                "购买动机" if i >= 2 else "消费场景",
                9 if i >= 2 else 5 if i == int(vibrant) else 1,
            )
        everyday = {
            k: Copy(headline=t, subtitle=n)
            for k, (t, n) in zip(ROLES, ANGLES.get(key, DEFAULT), strict=True)
        }
        add(Intent("日常使用者", "想了解日常用途和外观", "熟悉和自在", ()), everyday, "基础对照", 0)
        if not groups:
            for intent, lines in playbook()["未确认"]:
                add(intent, lines, "保守备选", 0)
        preferred = max(groups, key=lambda g: g.score)
        if observation.conflict and not brief.selling_points:
            groups = [
                Group(
                    Intent("待核对", "图片与品类不符", "中性", ()),
                    {
                        k: Copy(headline=h, subtitle=n)
                        for k, (h, n) in zip(
                            ROLES,
                            [
                                ("第一眼看哪里", "留意画面里的搭配"),
                                ("换个角度", "看看整体的线条"),
                                ("拉近看", "换个距离看细节"),
                            ],
                            strict=True,
                        )
                    },
                    "保守备选",
                    {},
                )
            ]
        hits = (
            retrieve(key, preferred.intent, positive, negative, " ".join(facts))
            if key and original_subject is not None
            else []
        )
        if hits:
            openings = []
            # 召回只给开场写法，购买理由和细节必须由本品提供。人群不匹配时保留原方案。
            for index, hit in enumerate(hits):
                matched = set(hit.tags.split()).intersection(preferred.intent.cues)
                relevant = any(t in positive for t in hit.tags.split())
                if preferred.scores["需求匹配"] > 0 and not relevant:
                    continue
                first = proposed_pair(hit.opening)
                if first is None:
                    continue
                openings.append((first, hit.id))
                bonus = 5 + 2 * int(bool(matched)) + 2 * int(relevant) - 3 * index
                if (
                    not matched
                    and not relevant
                    and not any(
                        t in preferred.intent.audience + preferred.intent.pain
                        for t in hit.tags.split()
                    )
                ):
                    bonus -= 2
                add(
                    preferred.intent,
                    preferred.copy | {Kind.SCENE: first},
                    "案例改写",
                    bonus,
                    hit.id,
                )
            # 从本品实拍中提取一个具体看点。搭配不同镜头，不借用案例的商品属性。
            angles = {
                "猫耳轮廓": ("一上场就认出你", "不开麦，也有自己的出场方式"),
                "圆形箱体": ("轮到谁来点歌", "把音乐放在朋友中间"),
                "外侧带子": ("背上周末的计划", "从地铁口走到山脚下"),
                "上肩效果": ("下班，去趟花店", "今天的搭配还差一束花"),
                "长柄刷头": ("赴约前，最后一刷", "给镜子里的自己留半分钟"),
                "浅粉瓶身": ("开会前，喝口水", "带上电脑，也带上这一瓶"),
                "两侧握柄": ("换只手，接着喝", "左右两侧，都有地方握"),
                "深调头梁": ("今天想听哪一首", "跟着前奏走过长街"),
                "贴身裤型": ("跟着镜子练一遍", "看清腿部线条，再调动作"),
                "宽松裤型": ("从工位走到球场", "换双跑鞋，赶上朋友的球局"),
                "蝴蝶结": ("赴约，带一份香", "把想说的话写进小卡片"),
                "细长瓶身": ("挑一支，跟今天走", "让心情来选出门的香"),
                "礼盒外观": ("想看你打开的样子", "把那句祝福藏在礼物里"),
            }
            if not preferred.scores["需求匹配"] and observation.cue:
                variation = preferred.copy.copy()
                if observation.cue in angles:
                    title, note = angles[observation.cue]
                    variation[Kind.SCENE] = Copy(headline=title, subtitle=note)
                if Kind.FEATURE not in locks and observation.cue in BENEFITS:
                    title, note = BENEFITS[observation.cue]
                    variation[Kind.FEATURE] = Copy(headline=title, subtitle=note)
                look = LOOK_INTENTS.get(observation.cue, preferred.intent)
                if not any(term in negative for term in look.cues):
                    add(look, variation, "本品看点", 10)
                if observation.cue not in angles and variation != preferred.copy:
                    for idx, (opening, ad_id) in enumerate(openings):
                        add(
                            look,
                            variation | {Kind.SCENE: opening},
                            "案例与本品",
                            10 - idx * 2,
                            ad_id,
                        )
        if not uncertain:
            for source, lines in suggestions(idea, proposals):
                accepted = safe_model_group(lines, source, profile, locks)
                if not accepted:
                    continue
                text = " ".join(phrase(p) for p in accepted.values())
                tokens = bigrams(text)
                matches = [
                    (
                        len(
                            tokens & bigrams(" ".join((*intent.cues, intent.pain, intent.emotion)))
                        ),
                        intent,
                        base,
                    )
                    for intent, base in options
                ]
                overlap, context, base = max(matches, key=lambda t: t[0])
                if not overlap:
                    context, base = preferred.intent, preferred.copy
                # 只用同一语境的本地文案填空。候选内部重复、用户禁用的题材不应胜出。
                if any(word in negative and word in text for i, _ in options for word in i.cues):
                    continue
                bonus = 4 + min(4, overlap) + min(3, len(accepted))
                # 兼容只提供标题的旧版图文接口。补入同一语境的辅助句再交给评审，
                # 不给未通过审核的原副标题补位，也不修改用户锁定的字段。
                if source == "视觉模型":
                    for role, pair in accepted.items():
                        if (
                            not lines[role].subtitle
                            and role in base
                            and base[role].subtitle != pair.headline
                        ):
                            accepted[role] = pair.model_copy(
                                update={"subtitle": base[role].subtitle}
                            )
                    bonus += 5
                if not overlap and preferred.scores["需求匹配"] > 0:
                    bonus = 0
                add(context, base | accepted, source, bonus, written=tuple(accepted))
        visual_drafts, draft_edits, draft_checks = [], [], Counter()
        if writer and original_subject is not None and key and not uncertain:
            from app.application.design.copy_revision import decisions, review_feature
            from app.application.design.selling import model_brief, prioritize, requested_voice

            primary = prioritize(facts, {label_fact(profile, key)}, request, [])

            decision = (
                decisions().get(primary[0])
                if primary and not brief.selling_points and not negative
                else None
            )
            context = {
                **(
                    {"核实词组": decision.anchor}
                    if decision and not requested_voice(request)
                    else {}
                ),
                "品类": key,
                **model_brief(facts, key, request),
                "主卖点": primary[0] if primary else "",
                "可用资料": sorted(set(buyer.facts).intersection(facts)) if buyer else [],
                "视觉提示": list(visible),
                "禁止推断": buyer.conflicts if buyer else [],
                **(
                    {"评价关注点": buyer.concern, "购买理由": buyer.motive, "支撑线索": buyer.basis}
                    if buyer and buyer.angle and buyer.basis in facts and not negative
                    else {}
                ),
                "人群假设": preferred.intent.audience,
                "顾虑": preferred.intent.pain,
                "感受": preferred.intent.emotion,
                "本品线索": list(facts),
                "写法": [h.move for h in hits],
            }
            try:
                drafts = writer(original_subject, context)
                model_status = "已返回" if drafts else "无有效候选"
            except BudgetExceeded:
                drafts = []
                model_status = "预算不足"
            except CopyFormatError:
                drafts = []
                model_status = "已响应，文案格式无效"
            except ModelHTTPError as exc:
                drafts = []
                model_status = f"请求失败 HTTP {exc.status}" + (
                    f" / {exc.code}" if exc.code else ""
                )
            except (StudioError, OSError):
                drafts = []
                model_status = "请求失败"
            for draft in drafts[:3]:
                lines = {k: proposed_pair(draft.get(k, "")) for k in ROLES}
                # 保留卖点备选，稍后仍须核对每一项锁定事实和独立审稿。
                if primary and not brief.selling_points and not negative:
                    option, edit, denied = review_feature(
                        draft.get(Kind.FEATURE, ""),
                        primary[0],
                        facts,
                        profile,
                        preferred.intent.pain,
                        grounded_feature,
                    )
                    if option and option not in visual_drafts:
                        visual_drafts.append(option)
                        draft_edits.append(edit)
                        draft_checks["修订通过" if edit else "原句通过"] += 1
                    else:
                        draft_checks[denied or "重复稿"] += 1
                if set(draft) == {"feature"}:
                    # 专项卖点稿只走 selling_copy，不能借整组候选绕过独立审核。
                    continue
                accepted = safe_model_group(lines, "多模态创作", profile, locks)
                if not ({Kind.SCENE, Kind.FEATURE} & accepted.keys()):
                    provided = [
                        pair
                        for k, pair in lines.items()
                        if pair and k not in locks and k != Kind.DETAIL
                    ]
                    if not provided:
                        reason = "场景或卖点未按主副句格式返回"
                    elif any(RISK.search(phrase(p)) or FILLER.search(phrase(p)) for p in provided):
                        reason = "存在无依据主张或空泛表达"
                    else:
                        reason = "品名、重复句或不可用文字"
                    rejected[reason] += 1
                    continue
                add(
                    preferred.intent,
                    preferred.copy | accepted,
                    "多模态创作",
                    7 + len(accepted),
                    written=tuple(accepted),
                )
        groups.sort(key=lambda g: (g.score, g.source in ("主模型", "视觉模型")), reverse=True)
        initial = groups[0]
        finalists = []
        with stage("design.copy_review") as review_span:
            for group in groups:
                verdict = review_copy(group.copy, locks, facts, forbidden)
                if verdict.reason:
                    rejected[verdict.reason] += 1
                    continue
                group.review = verdict.scores
                group.scores["独立评审"] = verdict.score
                # 独立评审不能让具体的购买痛点输给无关但易读的句子。
                if preferred.scores["需求匹配"] > 0 and group.intent == preferred.intent:
                    group.scores["符合首选需求"] = 6
                finalists.append(group)
            if not finalists:
                # 即便所有主题都被禁用，也不能把被否决的主张放回成品。
                neutral = {
                    k: locks.get(k, Copy(headline=t, subtitle=n)).model_copy()
                    for k, (t, n) in zip(ROLES, DEFAULT, strict=True)
                }
                finalists = [
                    Group(Intent("待核对", "缺少可用依据", "克制", ()), neutral, "保守备选", {})
                ]
            groups = sorted(finalists, key=lambda g: g.score, reverse=True)
            winner = groups[0]
            review_span.set_attribute("mopian.copy_rejected", sum(rejected.values()))
            review_span.set_attribute("mopian.copy_changed", winner is not initial)
        if (
            model_status == "已返回"
            and not visual_drafts
            and not any(g.source == "多模态创作" for g in groups)
        ):
            model_status = "候选未通过"
        basis = (
            "用途待核对"
            if uncertain
            else "用户需求"
            if winner.scores.get("需求匹配", 0) > 0
            else "本品信息"
            if reasons or visible
            else "场景假设"
        )
        if (
            winner.source in {"本品看点", "案例与本品"}
            and winner.copy[Kind.FEATURE] != preferred.copy[Kind.FEATURE]
        ):
            reasons[Kind.FEATURE] = "主体外观线索"
            basis = "本品信息"
        span.set_attribute("mopian.copy_groups", len(groups))
        span.set_attribute("mopian.copy_source", winner.source)
        return Selection(
            MarketingSummary(
                audience=winner.intent.audience,
                pain=winner.intent.pain,
                emotion=winner.intent.emotion,
                basis=basis,
                groups=len(groups),
                evidence=reasons,
                cue=observation.cue,
                visual_facts=list(visible),
                research=buyer,
                visual_drafts=visual_drafts,
                draft_edits=draft_edits,
                draft_checks=dict(draft_checks),
                label_fact=label_fact(profile, key)
                if reasons.get(Kind.FEATURE) in ("包装文字", "商品资料")
                else "",
                cases=[h.id for h in hits],
                selected=winner.source,
                selected_case=winner.case,
                written_roles=list(winner.written),
                copy_model=model_status,
                review_score=sum(winner.review.values()),
                review_changed=winner is not initial,
                rejections=dict(rejected),
            ),
            groups,
        )
