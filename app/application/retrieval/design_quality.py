"""设计图只参与参考，筛掉通用的营销、售后和纯文字页面。"""

import re

import numpy as np
from PIL import Image

UNSUITABLE = re.compile(
    r"质保|保修|退换|退货|正品承诺|售后服务|售后保障|好评返|购物须知|店铺公告|领券|优惠券|"
    r"官方授权|品牌授权|立即领取|防伪查询|扫码关注|关注店铺|会员专享|购物流程|物流说明|"
    r"warranty|coupon|shipping policy|refund|return policy|our mission|about us|guarantee",
    re.IGNORECASE,
)


def ocr_summary(reading):
    lines = reading.get("lines", [])
    text = " ".join(lines)
    return [len(lines), len(text), int(bool(UNSUITABLE.search(text)))]


def reject_design(photo: Image.Image, ocr, ad_margin: float):
    """保留带有少量标题的实拍与场景图。拒绝原因用于离线统计，不丢弃原始图片。"""
    w, h = photo.size
    lines, chars, bad = ocr
    if bad:
        return "service"
    if w / h > 2.65 or h / w > 3.4:
        return "banner"
    if lines >= 15 or chars >= 200:
        return "text"
    arr = np.asarray(photo.convert("RGB").resize((112, 112)), dtype=np.float32)
    lum = arr.mean(axis=2)
    flat = np.mean((lum > 242) | (lum < 12))
    chroma = np.mean(np.ptp(arr, axis=2) > 25)
    if (flat > 0.79 and chroma < 0.045) or flat > 0.91:
        return "sparse"
    if ad_margin > 0.012 or (ad_margin > 0 and (lines >= 7 or flat > 0.66)):
        return "graphic"
    return ""


# 同一图文空间内做风格对比。均为启发式信号，不作人工评分标签。
EDITORIAL = (
    "premium product campaign photography, balanced composition and soft lighting",
    "a beautiful lifestyle photo of a person using a product in a real setting",
    "a high end macro photograph of product details and material texture",
    "a professional advertising photograph with a clear focal point and copy space",
)
CLUTTER = (
    "a cluttered e-commerce price tag banner with red discount stickers and sales text",
    "a screenshot of a shopping page with a price and a buy button",
    "a dense text chart, product specification sheet or instruction manual",
    "a plain cutout on a completely white background with no design",
    "an empty background with only a logo or typography",
)


def aesthetics(photo, ocr, margin, style):
    """0–1 排序特征。画面风格、视觉层次、清晰度、留白和文字负担分别计分。"""
    lines, chars, _ = ocr
    lum = np.asarray(photo.convert("L").resize((128, 128)), dtype=np.float32)
    gy, gx = np.gradient(lum)
    energy = np.hypot(gx, gy)
    occupied = (energy > 13).reshape(8, 16, 8, 16).mean(axis=(1, 3))
    spread = float(np.mean(occupied > 0.07))
    edge_strength = float(np.percentile(energy, 96))
    contrast = float(np.percentile(lum, 93) - np.percentile(lum, 7))
    clarity = min(1, edge_strength / 27) * min(1, contrast / 85)
    space = max(0, 1 - abs(spread - 0.54) / 0.54)
    # 兼顾留白与画面主体。白底促销边条、过窄横幅不利于直接参考。
    white = float(np.mean(lum > 246))
    layout = space * min(1, 1.8 * min(photo.size) / max(photo.size)) * min(1, (1 - white) / 0.58)
    legibility = max(0, 1 - max(lines - 4, (chars - 60) / 10, 0) / 11)
    art = float(np.clip(0.5 + style / 0.105, 0, 1))
    substance = float(np.clip(-margin / 0.055, 0, 1))
    return float(0.42 * art + 0.20 * layout + 0.13 * clarity + 0.14 * legibility + 0.11 * substance)
