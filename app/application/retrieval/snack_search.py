"""零食类内识别和重排。只有同一商品的主图可为其设计图提供主体相似度。"""

import re

import numpy as np

from app.domain.catalog.snacks import GROUPS, Snack, snack_type

KINDS = tuple(GROUPS)


def described_snack(text):
    # 「给芒果干做一套图，参考薯片的风格」中前者才是待检索商品。
    primary = re.sub(r"(?:参考|借鉴|模仿|不要|排除)[^，。；,;\n]*", "", text)
    return snack_type(primary)


def infer_snack(text, reading, visual, similarities, kinds, background=None):
    """用户描述和包装上的品名优先。其余查询用类别文本和已排除自身的近邻投票。"""
    hint = described_snack(text)
    if hint.kind:
        return hint, "用户描述"
    hint = snack_type(reading)
    if hint.kind:
        return hint, "包装品名"
    if len(visual) != len(KINDS):
        return Snack(), ""
    # 先归一化两种证据。单张形状近似的包装不能覆盖清楚的图文语义。
    # 某些提示词会对所有中文包装打高分。用可参与检索的零食主图均值校准。
    relative = visual if background is None else visual - background
    text_probs = np.exp((relative - relative.max()) / 0.018)
    text_probs /= text_probs.sum()
    votes = np.zeros(len(KINDS))
    order = np.argsort(-similarities, kind="stable")[:7]
    if len(order) and similarities[order[0]] >= 0.54:
        for i in order:
            if similarities[i] >= 0.50 and kinds[i] in KINDS:
                votes[KINDS.index(kinds[i])] += np.exp(
                    (similarities[i] - similarities[order[0]]) / 0.048
                )
    if votes.sum():
        votes /= votes.sum()
        evidence = 0.55 * text_probs + 0.45 * votes
    else:
        if visual.max() < 0.22:
            return Snack(), ""
        evidence = text_probs
    first, second = np.argsort(-evidence)[:2]
    if evidence[first] < 0.28 or evidence[first] - evidence[second] < 0.055:
        return Snack(), ""
    return Snack(KINDS[first]), "图文语义与近邻" if votes.sum() else "图文语义"


def snack_scores(gallery, query, semantic, classic, same, specific, intent, design):
    """只在零食内重排。对关联很弱的图片保留相似度门槛，不靠品名强行补位。"""
    exact = np.zeros(len(same), dtype=bool)
    if query.form and gallery.forms is not None:
        exact = specific & (gallery.forms == query.form)
    if design:
        # 关联主图能区分带有相似背景、字体及配色的不同食品。
        parent = semantic
        if gallery.parents is not None:
            linked = gallery.parents @ query.visual
            parent = np.where(np.any(gallery.parents, axis=1), linked, semantic)
        valid = same & (
            (semantic >= 0.44)
            | ((semantic >= 0.34) & (parent >= 0.52) & (gallery.quality >= 0.40))
            | (specific & (semantic >= 0.32) & (gallery.quality >= 0.46))
        )
        # 美学分仍参与排序，限制高分通用素材反复抢占无关商品首位。
        scores = 0.36 * semantic + 0.28 * parent + 0.14 * classic + 0.22 * gallery.quality
        if intent is not None:
            scores = 0.87 * scores + 0.13 * np.clip((intent - 0.18) / 0.15, 0, 1)
    else:
        valid = same & ((semantic >= 0.44) | (specific & (semantic >= 0.38)))
        scores = 0.70 * semantic + 0.30 * classic
    # 缺少同类样本时按图像相关性回退，弱推断的奖励低于明确品名。
    if query.kind:
        boost = 0.24 if query.basis in ("用户描述", "包装品名") else 0.14
        scores = (1 - boost) * scores + boost * specific
    if query.form:
        scores = 0.88 * scores + 0.12 * exact
    return valid, scores
