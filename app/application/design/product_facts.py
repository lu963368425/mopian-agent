"""只在本品抠图中提取可复核的图案、色块及空间关系。没有证据就不产生对应候选。"""

import numpy as np
from PIL import Image


def _berry_fade(rgb, mask):
    # 按连续实物列分开看每支瓶子。整张图的红色占比可能来自包装或促销贴。
    columns = mask.mean(axis=0) > 0.60
    edges = np.flatnonzero(np.diff(np.r_[False, columns, False].astype(int)))
    for left, right in edges.reshape(-1, 2):
        if right - left < 10:
            continue
        inset = (right - left) // 4
        mid = slice(left + inset, right - inset)
        rows = np.where(mask[:, mid].mean(axis=1) > 0.9)[0]
        if rows.size < 86:
            continue
        samples = np.median(rgb[rows, mid], axis=1)
        # 跳过瓶盖和底部反光。在同一瓶的上、中、下三段取样，拒绝两截拼色。
        shoulder, middle, foot = [
            np.median(band, axis=0)
            for band in np.array_split(samples[int(0.30 * len(rows)) : int(0.86 * len(rows))], 3)
        ]
        r, g, b = shoulder
        if (
            r - g > 55
            and b - g > 12
            and r > b + 20
            and middle[1] > g + 10
            and foot[1] > middle[1] + 35
            and foot[0] > r + 45
            and np.quantile(np.abs(np.diff(samples[:, 1])), 0.99) < 65
        ):
            return True
    return False


def _trim(rgb, mask):
    # 只接受包面两侧位置对应的细窄红色点缀，拒绝单个红标和大片红色背景。
    r, g, b = rgb.transpose(2, 0, 1)
    red = mask & (r > 95) & (r > g + 24) & (r > b + 23)
    if red.sum() > mask.sum() * 0.018:
        return False
    lines = []
    for side in (red[30:110, :45], red[30:110, 75:]):
        ys, xs = np.where(side)
        if len(xs) < 5 or np.ptp(ys) < 4 or np.ptp(xs) > 6 or np.ptp(ys) < 1.5 * np.ptp(xs):
            return False
        lines.append(ys.mean())
    return abs(lines[0] - lines[1]) < 6


def visual_facts(key, subject, cue):
    if (
        subject is None
        or subject.mode != "RGBA"
        or min(subject.size) < 64
        or key
        not in {
            "鼠标",
            "充电器",
            "护肤品",
            "入耳式耳机",
            "背包",
            "手表",
            "键盘",
            "音箱",
            "香水",
            "手机壳",
            "运动鞋",
            "游戏耳机",
        }
    ):
        return ()
    px = np.asarray(subject.resize((120, 120), Image.Resampling.BOX), dtype=np.int16)
    rgb = px[:, :, :3]
    mask = px[:, :, 3] >= 235
    if mask.mean() < 0.20:
        return ()
    r, g, b = rgb.transpose(2, 0, 1)
    neutral = np.ptp(rgb, axis=2) < 26
    light = rgb.mean(axis=2)
    dark = (light < 109) & neutral & mask
    center = np.s_[23:78, 23:88]
    if (
        key in ("鼠标", "入耳式耳机")
        and dark.sum() > 0.72 * mask.sum()
        and dark[center].mean() > 0.53
    ):
        if key == "入耳式耳机":
            return ("深色耳塞",) if cue not in ("圆形耳塞", "耳柄轮廓") else ()
        cyan = mask & (b > r + 42) & (g > r + 12) & (b > 95)
        if 0.001 < cyan[16:105, 18:102].sum() / mask.sum() < 0.05:
            return ("黑色鼠身蓝色点缀",)
        return ("黑色鼠身",)
    if key == "充电器":
        pink = mask & (r > 208) & (r - g >= 10) & (r - g < 34) & (b - g > 3) & (b - g < 19)
        if pink.sum() > 0.54 * mask.sum() and pink[center].mean() > 0.49:
            return ("浅粉外壳",)
    if key == "护肤品":
        navy = mask & (r < 77) & (b > r + 26) & (b > g + 12) & (b < 153)
        if navy.sum() > 0.34 * mask.sum() and navy[center].mean() > 0.27:
            return ("深蓝包装",)
        peach = mask & (r > 200) & (r - g > 10) & (r - b > 8) & (abs(g - b) < 15)
        if peach.sum() > 0.62 * mask.sum() and peach[center].mean() > 0.55:
            return ("浅粉包装",)
    if key == "背包" and dark[center].mean() > 0.8:
        if _trim(rgb, mask):
            return ("深灰包面双侧红线",)
        if dark.sum() > 0.85 * mask.sum():
            return ("深色包面",)
    if key == "手表" and cue == "指针表盘":
        silver = neutral & mask & (light > 109) & (light < 238)
        if silver[center].mean() > 0.43 and np.std(light[center][silver[center]]) > 15:
            return ("银灰指针表盘",)
    if key == "键盘" and cue == "明亮键位":
        # 排除上方的灯饰和广告条。只有按键所在中下区域大面积明亮才描述浅色。
        lower = np.s_[55:96, 15:102]
        pale = mask & (light > 168) & (np.ptp(rgb, axis=2) < 67)
        if pale[lower].mean() > 0.46:
            # 两种辅色均需跨越多列，防止把单个指示灯或角标当成整排配色。
            pink = mask & (r > 185) & (r - g > 15) & (b - g > 2)
            apricot = mask & (r > 185) & (r - b > 35) & (g - b > 12)
            if all(
                sum(tile.mean() > 0.035 for tile in np.array_split(tint[lower], 4, axis=1)) >= 3
                for tint in (pink, apricot)
            ):
                return ("浅色键帽粉橙配色",)
            return ("浅色键帽",)
    if key == "香水" and _berry_fade(rgb, mask):
        return ("莓紫渐变瓶身",)
    if key == "手机壳" and cue == "金色纹理" and dark.sum() > 0.62 * mask.sum():
        gold = mask & (r > 135) & (r - g > 8) & (g - b > 16)
        if (
            0.002 < gold.sum() / mask.sum() < 0.085
            and sum(band.sum() >= 4 for band in np.array_split(gold, 4)) >= 3
        ):
            return ("墨黑底细金纹",)
    if key == "音箱" and subject.width > 1.45 * subject.height and dark.sum() > 0.56 * mask.sum():
        return ("深色横向箱体",)
    if key == "运动鞋" and subject.width > 1.3 * subject.height:
        mint = mask & (g > r + 32) & (b > r + 12) & (g > 132)
        if (
            mint[62:, :].sum() > 0.04 * mask.sum()
            and (mask & (light > 185) & neutral).sum() > 0.24 * mask.sum()
        ):
            return ("浅色鞋身青绿拼色",)
    if key == "游戏耳机" and dark.sum() > 0.55 * mask.sum():
        blue = mask & (b > 64) & (b > g + 17) & (g > r + 9)
        if 0.018 < blue.sum() / mask.sum() < 0.28:
            return ("深色配蓝",)
    return ()
