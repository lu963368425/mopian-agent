"""共用本机 CLIP 权重，比较全景和底部前景。不请求额外的视觉或生图服务。"""

import logging

import numpy as np

from app.application.evaluation.scene_quality import FOOD_SHAPES
from app.infrastructure.embedding.clip_model import ClipModel

logger = logging.getLogger(__name__)
PEANUTS = {
    "裹衣花生": (
        "round colorful crunchy coated peanuts, Japanese cracker nuts",
        "a close up of round coated nut snacks with crisp colorful cracker shells",
        "small round golden green and orange snack balls in a bowl",
    ),
    "带壳花生": (
        "raw whole peanuts in rough tan shells, unshelled peanuts",
        "a heap of peanuts in their natural ridged pods",
        "a close up of whole peanuts with shells on",
    ),
    "花生仁": (
        "a plate of plain shelled peanut kernels",
        "roasted red skinned peanut halves",
        "peeled boiled peanuts in a bowl",
    ),
}
RAW = {
    "薯片": ("整颗土豆", "whole raw unpeeled potatoes"),
    "爆米花": ("玉米棒", "yellow corn on the cob"),
    "芒果干": ("鲜芒果", "fresh whole mangoes with green and red skin"),
    "葡萄干": ("鲜葡萄", "a bunch of fresh grapes on a vine"),
    "牛肉干": ("生牛肉", "uncooked raw red beef steaks"),
}
EMPTY = (
    "an empty tabletop in a photo studio",
    "an abstract studio background without any food",
    "a plain clean background with a podium",
)


def prompts(form):
    if form == "实物":
        return {
            "空景": (
                "an empty seamless photo studio, plain wall and empty tabletop",
                "a minimalist empty background with soft shadows",
                "a blank gradient backdrop, smooth illuminated surface",
            ),
            "商品或包装": (
                "a product on display against a plain background",
                "a packaged product, carton or retail box on a table",
                "a household object photographed on a studio backdrop",
            ),
            "瓶罐或软管": (
                "a cosmetic bottle on display in a studio",
                "a close up product photo of an unbranded squeeze tube",
                "a jar of cream on a tabletop",
            ),
            "人物或道具": (
                "a human hand holding a product",
                "a collection of accessories and props on display",
                "a still life with food and decorative objects",
            ),
        }
    if form == "食品":
        return {
            form: ("a plate of food", "snacks and nuts", "a commercial food package"),
            "空景": EMPTY,
        }
    if form in PEANUTS:
        return {**PEANUTS, "空景": EMPTY}
    raw, caption = RAW[form]
    templates = ["a photograph of ", "a close up of ", "a plate of "]
    return {
        form: [t + FOOD_SHAPES[form] for t in templates],
        raw: [t + caption for t in templates],
        "空景": EMPTY,
    }


def decide(form, labels, scores):
    # 同组正负提示的分差仅作保守筛查，不能解释为识别概率。
    target = labels.index(form)
    empty = labels.index("空景")
    winners = scores.argmax(axis=1)
    for i, winner in enumerate(winners):
        if winner in (target, empty):
            continue
        margin = scores[i, winner] - max(scores[i, target], scores[i, empty])
        if margin >= (0.012 if i == 0 else 0.026) and scores[i, winner] >= 0.245:
            return labels[winner]
    if all(w == empty for w in winners):
        return "空景"
    if target in winners:
        return form
    return "形态不明确"


class FoodCheck:
    def __init__(self, path, index):
        self.path = path
        self.index = index
        self.model = None
        self.vectors = {}

    def _prototypes(self, form):
        choices = prompts(form)
        vectors = self.model.texts([p for group in choices.values() for p in group])
        return list(choices), vectors.reshape(len(choices), 3, -1).mean(axis=1)

    def matches_particle(self, image, expected):
        """候选必须来自上传图独立区域。对本品、包装碎片和陌生物体保守判别。"""
        try:
            if self.model is None:
                self.model = getattr(self.index, "model", None) or ClipModel(self.path)
            labels = [
                FOOD_SHAPES[expected],
                "a fragment of a wrapper, logo, or label",
                "a shadow or a stain",
                "a non-food object",
                "a round plastic bead",
            ]
            if expected in {"彩色裹衣花生", "裹衣花生", "带壳花生", "花生仁"}:
                labels.extend(
                    v[0] for k, v in PEANUTS.items() if k != expected.removeprefix("彩色")
                )
            scores = self.model.images([image])[0] @ self.model.texts(labels).T
            return bool(scores[0] >= 0.24 and scores[0] - max(scores[1:]) >= 0.018)
        except Exception as exc:  # noqa: BLE001 - 无法确认时不展示颗粒
            logger.warning("未验证上传图中的独立颗粒 %s", type(exc).__name__)
            return False

    def view_similarity(self, subject, photo):
        """对比两张完整商品视图，避免局部商标相似被当成整件相似。"""
        if self.model is None:
            self.model = getattr(self.index, "model", None) or ClipModel(self.path)
        a, b = self.model.images([subject, photo])
        return float(np.clip(a @ b, -1, 1))

    def detail_similarity(self, subject, photo):
        """用本机 CLIP 比较本品及其局部，只作不相干图片的过滤。"""
        if self.model is None:
            self.model = getattr(self.index, "model", None) or ClipModel(self.path)
        w, h = subject.size
        views = [subject] + [subject.crop((0, h * i // 4, w, h * (i + 2) // 4)) for i in range(3)]
        vectors = self.model.images([photo, *views])
        return float((vectors[1:] @ vectors[0]).max())

    def particle_scores(self, images, expected):
        """使用单粒描述与包装干扰项对照。分差只用于拒绝，不作分类概率。"""
        if self.model is None:
            self.model = getattr(self.index, "model", None) or ClipModel(self.path)
        if expected in {"彩色裹衣花生", "裹衣花生"}:
            target = [
                "a photo of a single round crunchy coated peanut snack",
                "a close up of a speckled crispy nut with a baked coating",
                "a close up photo of one round snack ball",
            ]
        else:
            target = [
                f"{prefix} {FOOD_SHAPES[expected]}"
                for prefix in ("one piece of", "a photo of", "a detailed close up of")
            ]
        negatives = [
            "a printed cartoon mascot",
            "a piece of shiny plastic packaging with lettering",
            "a product logo or label",
            "a round plastic bead",
        ]
        scores = self.model.images(images) @ self.model.texts(target + negatives).T
        positive = scores[:, : len(target)].mean(axis=1)
        return list(zip(positive, positive - scores[:, len(target) :].max(axis=1), strict=True))

    def __call__(self, image, expected):
        try:
            if self.model is None:
                self.model = getattr(self.index, "model", None) or ClipModel(self.path)
            form = "裹衣花生" if expected == "彩色裹衣花生" else expected
            if form not in self.vectors:
                self.vectors[form] = self._prototypes(form)
            labels, vectors = self.vectors[form]
            w, h = image.size
            views = [image, image.crop((0, h // 2, w // 2, h)), image.crop((w // 2, h // 2, w, h))]
            scores = np.asarray(self.model.images(views)) @ vectors.T
            if form == "实物":
                # 全景优先。局部强阳性也拒绝，低置信度底片不直接用于合成。
                for index, row in enumerate(scores):
                    winner = 1 + int(row[1:].argmax())
                    if row[winner] - row[0] > (0.004 if index == 0 else 0.023):
                        return labels[winner]
                return "空景" if scores[0, 0] >= max(scores[0, 1:]) else "形态不明确"
            return decide(form, labels, scores)
        except Exception as exc:  # noqa: BLE001 - 权重不可用时不触发下载或远程推理
            logger.warning("食品形态筛查不可用 %s", type(exc).__name__)
            return "未检测"
