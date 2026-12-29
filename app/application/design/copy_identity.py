"""从本品抠图构造有视觉依据的选购角度。禁止读取检索图、产品 ID 或测试标签。"""

import numpy as np
from PIL import Image

from app.domain.design.models import Copy

# 前后缀依赖同一块实拍颜色。只表达画面里的搭配，不推断材质、效果或规格。
PAIRS = {
    "键盘": ("指尖下的{}", "沿着一排排按键，看桌面配色"),
    "鼠标": ("掌心这抹{}", "和键盘放在一起，试试同色搭配"),
    "音箱": ("给{}留个位置", "放在唱片旁，给听歌角定个色调"),
    "头戴式耳机": ("耳畔的{}", "发丝与耳罩之间，留一道色彩"),
    "游戏耳机": ("耳畔的{}入镜", "开播前，让耳罩和桌搭呼应"),
    "入耳式耳机": ("耳边一点{}", "挑耳饰时，也想想这一点颜色"),
    "充电宝": ("包里的一抹{}", "和常用的充电线试试同色搭配"),
    "手机壳": ("翻到{}这一面", "对镜自拍，背面的配色也入镜"),
    "背包": ("背影里的{}", "搭件素色外套，衬出包身轮廓"),
    "手提包": ("手边这抹{}", "从袖口到包身，配一组邻近色"),
    "运动鞋": ("{}落在脚下", "卷起裤脚，露出鞋侧的线条"),
    "手表": ("腕间的{}", "卷起袖口，试试与表盘撞色"),
    "香水": ("光落在{}上", "换个角度，细看瓶身的光影"),
    "水瓶": ("桌边的{}", "沿着瓶身的轮廓，挑喜欢的配色"),
    "随行杯": ("杯身这一抹{}", "搭配常用的包，选同色或撞色"),
    "护肤品": ("瓶罐间的{}", "理一理梳妆台，按配色排开"),
    "充电器": ("插座旁的{}", "和桌面线材配成同色系"),
}


def accent(photo):
    im = photo.convert("RGBA")
    im.thumbnail((196, 196), Image.Resampling.BOX)
    r, g, b, a = np.array(im, dtype=np.int16).transpose(2, 0, 1)
    mask = a >= 245
    n = mask.sum()
    if n < 1800 or n / mask.size > 0.94:
        return ""
    hi, lo = np.maximum.reduce([r, g, b]), np.minimum.reduce([r, g, b])
    palette = {
        "青绿": (g > r + 37) & (g > b - 4) & (b > r + 15),
        "蓝色": (b > r + 38) & (b > g + 16),
        "粉色": (r > 177) & (g > 95) & (r > g + 24) & (b > g - 6) & (r > b + 9),
        "红色": (r > 140) & (r > g + 64) & (r > b + 57) & (g < 118) & (abs(g - b) < 26),
        "深灰": (hi - lo < 18) & (lo > 48) & (hi < 110),
        "黑色": hi < 62,
        "浅灰": (hi - lo < 12) & (lo > 148) & (hi < 220),
        "白色": (hi - lo < 11) & (lo >= 221),
    }
    for name, pixels in palette.items():
        area = mask & pixels
        if area.sum() / n < (0.52 if name in ("浅灰", "深灰", "黑色", "白色") else 0.2):
            continue
        if sum(np.count_nonzero(t) > n * 0.035 for t in np.array_split(area, 4)) >= 3:
            return name
    return ""


def styling(key, cutout):
    if key not in PAIRS or not cutout or not cutout.is_file():
        return None
    with Image.open(cutout) as photo:
        hue = accent(photo)
    if hue:
        head, note = PAIRS[key]
        return hue, Copy(headline=head.format(hue), subtitle=note)


def overlap(text, examples):
    """以连续四字覆盖率识别仅换标点或首尾的改写，避免对短商品术语误判。"""
    from app.application.evaluation.copy_review import compact

    line = compact(text).casefold()
    grams = {line[i : i + 4] for i in range(len(line) - 3)}
    return len(line) >= 7 and any(
        sum(g in source for g in grams) >= 0.65 * len(grams)
        for source in (compact(x).casefold() for x in examples)
    )


def differentiation(pair, facts, siblings):
    points = {}
    for part in (pair.headline, pair.subtitle):
        if any(len(f) >= 5 and f in part and len(part) <= len(f) + 2 for f in facts):
            points["照抄取证标签"] = -5
        if overlap(part, [s.headline + s.subtitle for s in siblings]):
            points["跨图复述"] = -5
    return points
