"""生成底片的入选条件。只读本品信息，不沿用检索图片中的食品描述。"""

import re
import unicodedata

import numpy as np
from PIL import ImageOps, ImageStat

from app.domain.catalog.snacks import SNACK, snack_type
from app.domain.design.art import SceneCheck
from app.domain.retrieval.references import category_for

# 这些外观描述只用于本地识别，不参与生成。
FOOD_SHAPES = {
    "彩色裹衣花生": "small round crunchy cracker balls, fully covered in crisp baked coatings of golden amber, pale ivory and herb-speckled green, all spherical and intact",
    "裹衣花生": "small round crunchy cracker balls with an intact crisp baked coating, all spherical",
    "带壳花生": "natural whole peanuts with their tan ridged pods intact",
    "花生仁": "shelled roasted peanut kernels and halves, no pods",
    "薯片": "thin, golden, curled slices of crisply fried potato",
    "爆米花": "white fluffy popped popcorn with delicate crinkled edges",
    "芒果干": "thin slices of dried golden mango with wrinkled edges",
    "葡萄干": "small dry raisins with wrinkled skin",
    "牛肉干": "dry strips of cured beef jerky with coarse fibers",
}


def is_food(plan, request=""):
    if plan.source and plan.source.food:
        return True
    study = plan.references
    if study and (study.category == SNACK or study.art and study.art.advice.foreground == "food"):
        return True
    values = [plan.profile.category, plan.profile.name, plan.brief.name, request]
    values.extend(s.text.headline for s in plan.shots if s.text)
    return any(
        category_for(value) == SNACK
        or snack_type(value).form
        or re.search(r"食品|零食|食物|颗粒|坚果|散落|snacks?|peanuts?|food", value, re.IGNORECASE)
        for value in values
        if value
    )


def expected_food(plan):
    name = plan.profile.name or plan.brief.name
    form = snack_type(name).form
    if form == "花生":
        if re.search("多彩|五彩|缤纷|彩色裹衣", name):
            return "彩色裹衣花生"
        if re.search("裹衣|脆皮|鱼皮|日本豆", name):
            return "裹衣花生"
        if re.search("去壳|脱壳|花生仁|花生米", name):
            return "花生仁"
        if re.search("带壳|连壳", name):
            return "带壳花生"
    if "葡萄干" in name:
        return "葡萄干"
    return form if form in FOOD_SHAPES else ""


def script_like(pic):
    """补充 OCR 对生造字的漏检。找连续多行的高对比重复竖笔画。"""
    gray = np.asarray(pic.convert("L").resize((640, 640)), dtype=np.int16)
    edges = np.abs(np.diff(gray, axis=1)) > 75
    rows = edges.sum(axis=1) >= 9
    bounds = np.flatnonzero(np.diff(np.r_[0, rows.astype(int), 0]))
    for y, end in bounds.reshape(-1, 2):
        height = end - y
        if not 8 <= height <= 124:
            continue
        band = edges[y:end]
        cols = np.flatnonzero(band.sum(axis=0) >= max(2, height * 0.12))
        if len(cols) < 15 or np.ptp(cols) < height * 1.7:
            continue
        # 线条分布需有笔画的密度和稳定性，排除单条轮廓与大面积自然纹理。
        if np.median(band.sum(axis=1)) >= 12 and len(cols) >= 0.22 * np.ptp(cols):
            return True
    return False


def marked(text):
    """兼容空格、全角、英文连字符和 OCR 把大写 I 识别为小写 l 或数字 1。"""
    compact = re.sub(r"[\s·:：_‐‑–—-]+", "", unicodedata.normalize("NFKC", text)).lower()
    return bool(re.search(r"a[il1](?:生成|合成|generated|created)|generatedbyai", compact))


def mark_region(scene, text, reader):
    if marked(text):
        return "full"
    if not reader:
        return "unchecked"
    # 小字叠在复杂背景上时全图 OCR 容易漏读。只对检测用的局部副本增强对比度。
    w, h = scene.size
    corner = scene.crop((int(w * 0.788), int(h * 0.89), w, h)).convert("L")
    return "corner" if marked(reader(ImageOps.autocontrast(corner, cutoff=2))) else "none"


def has_source_mark(scene, text, reader):
    return mark_region(scene, text, reader) in {"full", "corner"}


def inspect_scene(scene, plan, reader=None, classify=None):
    reasons = []
    stats = ImageStat.Stat(scene.convert("L").resize((64, 64)))
    if stats.stddev[0] < 1.5 and (stats.mean[0] < 4 or stats.mean[0] > 251):
        reasons.append("背景为纯黑或纯白")
    # 整张弃用带来源标识的底片，不修改底片或存储 OCR 原文。
    text = reader(scene) if reader else ""
    region = mark_region(scene, text, reader)
    if region in {"full", "corner"}:
        reasons.append("背景带有生成标识")
        if scene.info.get("watermark_enabled") is False:
            reasons.append("已发送无水印参数，但返回图仍命中标识，请核对智谱账号去水印申请状态")
    elif re.search(r"[\u3400-\u9fff]{2}|[a-zA-Z0-9]{3,}|[¥￥]\s*\d", re.sub(r"\s+", "", text)):
        reasons.append("背景含额外文字")
    elif script_like(scene):
        reasons.append("背景疑似有成行文字")
    expected = expected_food(plan) or ("食品" if is_food(plan) else "实物")
    # 纯色底片可直接验证。其他非食品类与食品类均须筛查实物。
    if expected == "实物" and all(lo == hi for lo, hi in scene.convert("RGB").getextrema()):
        observed = "空景"
    else:
        observed = classify(scene, expected) if classify else "未检测"
    if observed == "未检测":
        reasons.append("无法确认空景")
    elif observed != "空景":
        reasons.append(f"背景疑似含非原图实物（{observed}）")
    return SceneCheck(
        accepted=not reasons,
        reasons=reasons,
        expected=expected,
        observed=observed,
        mark_region=region,
        watermark_enabled=scene.info.get("watermark_enabled"),
        response_sha256=scene.info.get("response_sha256", ""),
    )
