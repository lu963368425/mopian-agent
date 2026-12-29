"""本品视觉线索。只检测可见的结构或造型，不能从图像推断性能、材料或包装内件。"""

import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.domain.design.models import Copy

# 每行是一组互斥的外观假设。空标题行是反例，不推断未观察到的特征。
VIEWS = {
    "运动裤": (
        (
            "a person wearing fitted black leggings",
            "贴身裤型",
            "腿侧这道线",
            "从腰头看到脚踝的走向",
        ),
        ("a person wearing loose sweatpants", "宽松裤型", "裤脚留了多少余量", "侧面看看裤腿的宽窄"),
        ("a pair of shorts", "", "", ""),
    ),
    "水瓶": (
        ("a plain water bottle with a carrying strap", "", "", ""),
        (
            "a simple minimalist cylindrical pink thermos on white background",
            "浅粉瓶身",
            "浅粉留在手边",
            "工位上添一点柔和的粉",
        ),
        ("a water bottle with two handles", "两侧握柄", "两边都能握", "两侧握柄，左右都能拿"),
        ("a water bottle with a straw", "", "", ""),
    ),
    "游戏耳机": (
        ("cat ears gaming headset", "猫耳轮廓", "戴上猫耳再开局", "队友还没上线，造型先到位"),
        (
            "gaming headphones with a boom microphone",
            "伸出的麦杆",
            "轮到你开麦",
            "顺着耳罩，看麦杆的位置",
        ),
        ("plain music headphones without a boom mic", "", "", ""),
    ),
    "头戴式耳机": (
        (
            "two tone bright colorful over ear headphones",
            "撞色耳罩",
            "耳边添一笔",
            "用耳罩的撞色呼应穿搭",
        ),
        (
            "black monochrome over ear headphones",
            "深调头梁",
            "深调头梁",
            "配一件浅外套，轮廓更分明",
        ),
        ("white headphones or earbuds in a box", "", "", ""),
    ),
    "入耳式耳机": (
        (
            "short round button earbuds in open charging case",
            "圆形耳塞",
            "圆圆一对",
            "打开盒盖，看看耳塞的弧度",
        ),
        (
            "long stem earbuds sticking out of a charging case",
            "耳柄轮廓",
            "耳边这小段",
            "顺着耳柄看线条",
        ),
        ("headphones in retail box", "", "", ""),
    ),
    "手机壳": (
        (
            "black phone case with gold marble pattern",
            "金色纹理",
            "把纹路拉近看",
            "深浅交错，背面也有风景",
        ),
        (
            "phone case with a large circular ring on the back",
            "背面圆环",
            "翻过来，有个圆",
            "镜头之外，圆环也抢眼",
        ),
        ("a plain protective phone cover", "", "", ""),
    ),
    "音箱": (
        ("long rectangular soundbar speaker", "横向箱体", "顺着桌边摆", "横向线条，呼应桌面"),
        (
            "a small round bluetooth speaker with a loop",
            "圆形箱体",
            "桌角画个圆",
            "让圆弧打破一桌直线",
        ),
        ("a pair of upright stereo speakers", "", "", ""),
    ),
    "手表": (
        (
            "analog watch hands on metal wristwatch",
            "指针表盘",
            "看指针走一格",
            "袖口露出一小段时间",
        ),
        (
            "digital smartwatch with a round black screen",
            "圆形表面",
            "抬手，露个圆",
            "圆形表面，配一截利落袖口",
        ),
        ("square digital watch", "", "", ""),
    ),
    "运动鞋": (
        (
            "colorful athletic running sneaker with laces",
            "撞色鞋身",
            "把亮点留在脚边",
            "一身素净，留鞋身来抢镜",
        ),
        ("grey casual sneakers with white soles", "浅色鞋底", "浅底勾一笔", "侧面看，轮廓更分明"),
        ("solid black shoe", "", "", ""),
    ),
    "背包": (
        (
            "minimalist black backpack with clean sleek front",
            "简洁包面",
            "背影也利落",
            "简洁的包面，衬衫外套都好搭",
        ),
        (
            "rugged backpack with buckles and long straps",
            "外侧带子",
            "背影添点户外感",
            "外侧带子，让轮廓更有层次",
        ),
        ("a canvas tote bag with short handles", "", "", ""),
    ),
    "手提包": (
        (
            "a brown handbag being carried over a shoulder",
            "上肩效果",
            "上肩是什么样",
            "看看提带和肩膀之间的距离",
        ),
        ("a handbag with handles on white background", "", "", ""),
        ("a backpack", "", "", ""),
    ),
    "护肤品": (
        ("an open jar of face cream", "开罐形态", "打开盖，看看这一罐", "从开口看膏体的样子"),
        ("a tube of skincare cream", "管状包装", "洗漱台上留支它", "顺着管身找到开口那端"),
        ("a bottle of skin care serum", "", "", ""),
    ),
    "彩妆": (
        (
            "open eyeshadow palette with colorful square pans",
            "分格彩盘",
            "今天先挑哪一格",
            "把相邻两格放在一起看",
        ),
        (
            "open mascara tube with a black wand brush",
            "长柄刷头",
            "先看看这把刷",
            "刷头的轮廓，近一点看",
        ),
        ("a makeup pouch or foundation cream", "", "", ""),
    ),
    "唇妆": (
        (
            "a lipstick with a smear of lipstick swatch",
            "唇妆试色",
            "这一抹有多深",
            "对照试色，再挑唇色深浅",
        ),
        ("luxury boxed lipstick gift set", "礼盒外观", "开盒的小仪式", "打开看看，先喜欢哪一处"),
        ("a single plain lip balm tube", "", "", ""),
    ),
    "香水": (
        (
            "a perfume bottle decorated with a bow",
            "蝴蝶结",
            "瓶颈系一朵结",
            "还没闻到香，先看见蝴蝶结",
        ),
        ("a set of small slim perfume bottles", "细长瓶身", "细长一排", "并排看，先被哪一支吸引"),
        ("a single plain perfume bottle", "", "", ""),
    ),
    "鼠标": (
        (
            "wired computer mouse with visible cable",
            "上方线缆",
            "沿着线看过来",
            "从线头到指尖的弧度",
        ),
        (
            "side view of an ergonomic computer mouse",
            "侧面曲线",
            "顺着手掌这道弯",
            "选之前，先看侧面弧度",
        ),
        ("top view of a plain wireless mouse", "", "", ""),
    ),
}


VIEWS["随行杯"] = VIEWS["水瓶"]


@dataclass(frozen=True)
class Observation:
    cue: str = ""
    detail: Copy | None = None
    conflict: bool = False


@lru_cache(maxsize=48)
def vectors(model, phrases):
    return model.texts(["a product photo of " + p for p in phrases])


def observe(model, subject, category):
    if model is None or subject is None or not category:
        return Observation()
    views = VIEWS.get(category, ())
    # 键盘目录偶尔混入纯人物宣传照，不能据标签补写键帽特征。
    if category == "键盘":
        views = (
            ("an esports team portrait", "非商品", "", ""),
            ("a computer keyboard with rows of keys", "", "", ""),
            ("a person typing at a desk", "", "", ""),
            (
                "colorful keyboard on a desk with lights",
                "明亮键位",
                "键位也能搭配",
                "近看亮调在指尖的排列",
            ),
        )
    if not views:
        return Observation()
    try:
        labels = vectors(model, tuple(v[0] for v in views))
        scores = labels @ model.images([subject])[0]
        first, second = np.argsort(-scores, kind="stable")[:2]
        if (
            not np.isfinite(scores).all()
            or scores[first] < 0.245
            or scores[first] - scores[second] < 0.024
        ):
            return Observation()
        _, cue, head, note = views[first]
        if cue == "浅粉瓶身":
            px = np.asarray(subject.convert("RGBA").resize((64, 64)), dtype=np.int16)
            r, g, b, a = px.transpose(2, 0, 1)
            if (
                np.mean((a > 244) & (r > 175) & (r - g > 14) & (r - b > 6) & (abs(g - b) < 26))
                < 0.18
            ):
                return Observation()
        if cue == "非商品":
            return Observation(conflict=True)
        return Observation(cue, Copy(headline=head, subtitle=note)) if cue else Observation()
    except Exception as exc:  # noqa: BLE001 - 本地视觉编码不可用时放弃外形推测
        logging.getLogger(__name__).warning("外观线索不可用 %s", type(exc).__name__)
        return Observation()
