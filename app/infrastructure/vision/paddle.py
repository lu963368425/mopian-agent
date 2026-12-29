"""PaddleOCR PP-OCRv5 mobile ONNX. Bounded horizontal package-label reader."""

import numpy as np
from PIL import Image

from app.application.harness.trace import measured
from app.infrastructure.embedding.clip_model import session
from app.infrastructure.embedding.multichannel import IMAGENET, STD
from app.infrastructure.embedding.multichannel_weights import verify
from app.infrastructure.embedding.visual_encoder import rgb
from app.infrastructure.inference.client import bind


def boxes(prob):
    """Run-length components on the DB mask; unclip horizontally printed text."""
    h, w = prob.shape
    groups = {}
    previous = []
    for y, row in enumerate(prob > 0.30):
        runs = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        current = []
        for a, b in runs.tolist():
            match = {key for x, z, key in previous if x <= b and z >= a}
            key = min(match, default=(y, a))
            left, top, right = a, y, b
            for old in match:
                l, t, r, _ = groups.pop(old)
                left, top, right = min(l, left), min(t, top), max(r, right)
            if len(match) > 1:
                previous = [(x, z, key if k in match else k) for x, z, k in previous]
                current = [(x, z, key if k in match else k) for x, z, k in current]
            groups[key] = (left, top, right, y + 1)
            current.append((a, b, key))
        previous = current
    found = []
    for x, y, r, b in groups.values():
        dx, dy = r - x, b - y
        if dx < 6 or dy < 3 or dy > dx * 1.5 or prob[y:b, x:r].mean() < 0.47:
            continue
        margin = max(2, round(1.5 * dx * dy / (2 * (dx + dy))))
        found.append(
            (
                dx * dy,
                (max(0, x - margin), max(0, y - margin), min(w, r + margin), min(h, b + margin)),
            )
        )
    return [rect for _, rect in sorted(found, reverse=True)[:16]]


def decode_ctc(scores, alphabet):
    if scores.shape[-1] != len(alphabet):
        raise ValueError("PP-OCR 字典与模型不匹配")
    ids = scores.argmax(axis=-1)
    take = (ids != 0) & (ids != np.r_[0, ids[:-1]])
    if not take.any() or scores.max(axis=-1)[take].mean() < 0.72:
        return ""
    return "".join(alphabet[i] for i in ids[take]).strip()[:80]


class PaddleReader:
    def __init__(self, root):
        self.remote = bind("ocr", root, type(self))
        if self.remote:
            return
        for name in ("det.onnx", "rec.onnx"):
            verify(root / name)
        self.det = session(root / "det.onnx")
        self.rec = session(root / "rec.onnx")
        dictionary = self.rec.get_modelmeta().custom_metadata_map["character"]
        self.alphabet = ["", *dictionary.split("\n"), " "]

    @measured("local.ppocrv5.package")
    def read(self, image):
        if self.remote:
            return self.remote("ocr", image)
        image = rgb(image)
        scale = min(2, 768 / max(image.size))
        dims = tuple(max(32, round(size * scale / 32) * 32) for size in image.size)
        photo = image.resize(dims, Image.Resampling.BILINEAR)
        pixels = np.asarray(photo, np.float32)[:, :, ::-1]
        data = ((pixels / 255 - IMAGENET) / STD).transpose(2, 0, 1)[None]
        prob = self.det.run(None, {"x": data.copy()})[0][0, 0]
        regions = boxes(prob)
        if not regions:
            return ""
        crops = [photo.crop(rect) for rect in regions]
        widths = [min(640, max(8, round(48 * im.width / im.height))) for im in crops]
        batch = np.zeros((len(crops), 48, max(320, max(widths)), 3), dtype=np.float32)
        for i, (crop, width) in enumerate(zip(crops, widths, strict=True)):
            arr = np.asarray(crop.resize((width, 48), Image.Resampling.BILINEAR), np.float32)
            batch[i, :, :width] = arr[:, :, ::-1] / 127.5 - 1
        scores = self.rec.run(None, {"x": batch.transpose(0, 3, 1, 2).copy()})[0]
        lines = [decode_ctc(row, self.alphabet) for row in scores]
        return " ".join(dict.fromkeys(line for line in lines if len(line) > 1))
