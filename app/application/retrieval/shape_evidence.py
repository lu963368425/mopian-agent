"""Confusable products need visual parts and counterexamples, not just broad class names."""

import re

import numpy as np

from app.application.retrieval.semantic_search import LABELS

# Distinct physical forms, with nearby hard negatives. These descriptions are not ad copy.
PARTS = {
    "音箱": (
        "portable cylindrical bluetooth loudspeaker covered in woven fabric mesh with volume buttons",
        "a small portable speaker with a perforated grille and a strap",
        "a smart speaker for listening to music, round speaker grille on a table",
        "a portable boombox stereo speaker with a carrying handle",
    ),
    "入耳式耳机": (
        "small in-ear earphones with silicone rubber ear tips and wires",
        "a pair of tiny wireless earbuds in an open charging case",
        "hook shaped open ear sports earbuds that go around individual ears",
        "two in ear bluetooth buds with short stems",
    ),
    "头戴式耳机": (
        "a pair of cushioned over ear music headphones with a padded headband",
        "noise cancelling headphones with large oval ear cups",
    ),
    "游戏耳机": (
        "a gaming headset with an attached boom microphone in front of the mouth",
        "over ear computer gaming headphones with a long microphone arm",
    ),
    "彩妆": (
        "a tube of mascara and a black bristle eyelash brush wand",
        "a small open pot of concealer skin tone makeup with a lid",
        "face foundation liquid makeup in a bottle",
        "a pressed powder blush compact or eyeshadow palette",
    ),
    "护肤品": ("a white cream moisturizer in a jar", "facial serum in a dropper bottle"),
    "唇妆": ("an open stick of lipstick", "lip gloss tube with a sponge applicator"),
    "香水": ("a decorative glass perfume spray bottle",),
    "充电宝": ("a portable power bank battery with USB charging ports",),
    "充电器": ("a wall power adapter with a plug and metal prongs",),
    "水瓶": ("a reusable drinking bottle with screw cap and a narrow neck",),
    "随行杯": ("a travel mug with a handle, lid or straw",),
    "鼠标": ("a computer mouse with a scroll wheel",),
    "键盘": ("a typing keyboard with rows of keys", "a mechanical keyboard key switch"),
    "手机壳": ("a protective phone case with camera cutouts",),
}
PHRASES = tuple("a product photo of " + phrase for parts in PARTS.values() for phrase in parts)
OWNERS = tuple(c for c, phrases in PARTS.items() for _ in phrases)

# Compare isolated objects with visually similar alternatives when the full image
# is dominated by packaging, an ad banner or blank space.
CROP_PHRASES = tuple(
    "a product photo of " + description
    for description in (
        "a black cylindrical home smart speaker with a touch display on top and a fabric grille at the bottom",
        "a computer mouse with a scroll wheel seen from above",
        "semicircular wireless earbuds case with earbuds in the case",
        "a small open makeup pot containing a brown cosmetic with the lid off next to it",
        "an open jar of white moisturizing skin cream",
        "a twist up solid balm stick for hydrating skin",
        "a mascara wand with a visible brush for eyelashes",
    )
)

HEADSETS = ("头戴式耳机", "游戏耳机", "入耳式耳机")
FOCUS = (*HEADSETS, "音箱", "彩妆")
HINTS = (
    ("入耳式耳机", r"入耳式|耳塞式|耳夹式|耳挂式|真无线|ear\s?buds|in.ear|\btws\b"),
    ("游戏耳机", r"(?:电竞|游戏)(?:无线|头戴式)?耳(?:机|麦)|gaming headset|7[.]1环绕"),
    ("水瓶", r"运动水壶|运动水瓶|drinking bottle"),
    ("音箱", r"蓝牙音[响箱]|扬声器|音箱|低音炮|bluetooth speaker|loudspeaker"),
    ("键盘", r"键盘|机械轴|(?:茶|红|青|黑)轴|keyboard|keycaps"),
    ("充电宝", r"充电宝|移动电源|power bank|[1-9]\d{4,5}\s*mAh"),
)


def silhouette(subject):
    """Recognize two disconnected earpieces or a lateral microphone below the ear cup."""
    mask = np.asarray(subject.convert("RGBA").getchannel("A").resize((80, 80))) > 128
    cols = np.flatnonzero(mask.any(axis=0))
    if len(cols) < 20:
        return ""
    if mask.mean() < 0.26 and mask[-15:].mean() < 0.15 and mask[:40].mean() > 0.08:
        return "wires"
    # Count substantial separated parts, ignoring detached annotation and dust.
    work = mask.copy()
    sizes = []
    for i, j in zip(*np.nonzero(work), strict=True):
        if not work[i, j]:
            continue
        stack = [(int(i), int(j))]
        n = 0
        while stack:
            y, x = stack.pop()
            if not (0 <= y < 80 and 0 <= x < 80 and work[y, x]):
                continue
            work[y, x] = False
            n += 1
            stack.extend(((y + 1, x), (y - 1, x), (y, x - 1), (y, x + 1)))
        if n >= 150:
            sizes.append(n)
    if len(sizes) >= 3:
        return "pieces"
    for side in (mask, mask[:, ::-1]):
        # A boom is a thin horizontal strip extending clear of the headband.
        edge = side[49:, :21].sum(axis=0)
        # Thin stems are often broken by segmentation. A short gap can be
        # bridged in the classifier only, never in the product pixels.
        if (
            side[:49, :15].mean() < 0.06
            and side[49:, :15].mean() > 0.035
            and (edge > 0).sum() >= 16
            and (edge[:5] > 0).any()
            and (edge[-4:] > 0).any()
            and side[49:, :15].sum(axis=0).mean() < 13
        ):
            return "mic"
    return ""


def resolve_parts(base, explicit, reading, near, labels, broad, raw, centers, subject, crop=None):
    """Require support independent of the winning part. Keep ambiguous classes open."""
    if explicit or len(near) < 5 or max(near) < 0.50 or base not in ("", *PARTS):
        return ""
    seen = {LABELS[j] for j in labels[np.argsort(-near, kind="stable")[:12]]}
    likely = {LABELS[j] for j in np.argsort(-broad)[:4]}
    supported = seen | likely
    for label, pattern in HINTS:
        if re.search(pattern, reading, re.IGNORECASE) and (
            label in supported
            or (label in HEADSETS and supported.intersection(HEADSETS))
            or (label == "键盘" and re.search("轴.*按键", reading))
        ):
            return label
    if raw is None or len(raw) != len(PHRASES):
        return ""
    # Center similarity against eligible items only: different text prototypes have
    # different activation levels. Take the best matching physical form in each family.
    parts = raw - centers
    scores = {
        name: max(float(s) for c, s in zip(OWNERS, parts, strict=True) if c == name)
        for name in PARTS
    }
    order = sorted(scores, key=scores.get, reverse=True)
    first, second = order[:2]
    gap = scores[first] - scores[second]
    if crop is not None:
        speaker, mouse, buds, pigment, cream, balm, brush = crop
        if (
            base == "鼠标"
            and first == "音箱"
            and first in likely
            and speaker > 0.28
            and speaker > max(mouse, buds) + 0.005
            and subject.height > subject.width
        ):
            return first
        if (
            not base
            and {first, second} == {"彩妆", "护肤品"}
            and subject.width > 1.2 * subject.height
            and pigment > 0.30
            and pigment > max(cream, mouse, buds, balm, brush, speaker) + 0.015
        ):
            return "彩妆"
    if base == "护肤品" and first == "彩妆":
        # Foundation and skincare often share an identical bottle silhouette.
        # Preserve a neighbourhood majority unless the packaging/brush contradicts it.
        closest = labels[np.argsort(-near, kind="stable")[:5]]
        if (closest == LABELS.index(base)).sum() >= 3 and (
            crop is None or brush <= max(balm, cream)
        ):
            return ""
    if (
        first == "音箱"
        and first in supported
        and scores[first] >= 0.09
        and (gap >= 0.008 or (not base and first in seen and first in likely))
    ):
        return first
    if first in HEADSETS and likely.intersection(HEADSETS) and scores[first] > 0.085:
        shape = silhouette(subject)
        if shape in ("pieces", "wires") and "入耳式耳机" in likely:
            return "入耳式耳机"
        if shape == "mic" and "游戏耳机" in likely and first != "入耳式耳机":
            return "游戏耳机"
        if first == "入耳式耳机" and gap >= 0.008:
            return first
        if first == "游戏耳机" and gap >= 0.006 and "游戏耳机" in seen:
            return first
    if (
        first == "彩妆"
        and "彩妆" in supported
        and gap >= 0.009
        and scores[first] > 0.10
        and base in ("", "彩妆", "唇妆", "护肤品", "香水")
    ):
        return first
    if first in ("键盘", "手机壳") and not base and first in likely and gap > 0.015:
        return first
    return ""
