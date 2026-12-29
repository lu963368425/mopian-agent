"""本机双塔推理。模型固定版本，服务进程不下载文件、不执行模型仓库代码。"""

import hashlib
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from app.application.harness.trace import measured
from app.domain.catalog.discovery import QUERIES
from app.infrastructure.embedding.visual_encoder import rgb
from app.infrastructure.inference.client import bind

REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
MODEL = "Xenova/clip-vit-base-patch32"
FILES = {
    "vision_model_fp16.onnx": "35c4e0fb0aeee527dcde1693520b214a34424a786babd530f35366bad5844efd",
    "text_model_fp16.onnx": "df587ffbf248bf20d44fa6e16adc5ebc27ead691860e5333dbdaab5fd6bf3f6e",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "preprocessor_config.json": "6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
}
VERSION = f"clip-b32:{REVISION}:rgb-pad224-v1"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

ALIASES = {
    "头戴式耳机": "headband headphones for music",
    "游戏耳机": "gaming headphones with boom microphone and RGB lighting",
    "入耳式耳机": "in-ear earphones with charging case",
    "充电器": "power adapter wall plug with usb ports",
    "充电宝": "portable external battery charger for mobile phones",
    "随行杯": "insulated travel tumbler cup with straw or handle",
    "唇妆": "lip gloss or lip balm",
    "护肤品": "skincare cosmetic cream or lotion",
    "彩妆": "face makeup powder blush palette or foundation",
    "运动裤": "athletic sweatpants or leggings",
    "手提包": "handbag with handles",
    "手表": "wristwatch or smartwatch",
    "香水": "glass perfume fragrance bottle",
}
CATEGORIES = tuple(QUERIES)
GOOD = [
    "a detailed product photograph for an online shop",
    "a lifestyle photo of a person using a product",
    "a close up photograph of a product feature",
    "a product advertising poster with product photos",
]
BAD = [
    "a white page with only black text",
    "a text document listing specifications in a table",
    "a coupon and sale price banner",
    "a logo icon or warranty badge",
    "a page of legal terms and conditions without photos",
]


def verify(path: Path, digest: str):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"CLIP 校验失败 {path.name}")


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if x.shape[-1] != 512 or not np.isfinite(n).all() or (n < 1e-6).any():
        raise ValueError("CLIP 向量无效")
    return x / n


def session(path):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def preprocess(im):
    # 保留长条详情图两端信息；查询和索引用相同的补边、缩放及归一化。
    pic = ImageOps.pad(rgb(im), (224, 224), method=Image.Resampling.BICUBIC, color="white")
    a = np.asarray(pic, dtype=np.float32) / 255
    return ((a - MEAN) / STD).transpose(2, 0, 1)


class ClipModel:
    def __init__(self, root):
        self.remote = bind("clip", root, type(self))
        if self.remote:
            return
        for name, digest in FILES.items():
            verify(root / name, digest)
        self.vision = session(root / "vision_model_fp16.onnx")
        self.root = root
        self.lock = Lock()
        self.text = None

    @measured("local.clip.images")
    def images(self, images):
        if self.remote:
            return self.remote("clip", images)
        a = np.ascontiguousarray(np.stack([preprocess(x) for x in images]))
        with self.lock:
            return unit(self.vision.run(["image_embeds"], {"pixel_values": a})[0])

    @measured("local.clip.texts")
    def texts(self, prompts):
        if self.remote:
            return self.remote("clip_text", prompts)
        from tokenizers import Tokenizer

        with self.lock:
            if self.text is None:
                self.text = session(self.root / "text_model_fp16.onnx")
                self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
                self.tokenizer.enable_truncation(max_length=77)
                self.tokenizer.enable_padding(pad_id=0)
            ids = np.array([t.ids for t in self.tokenizer.encode_batch(prompts)], dtype=np.int64)
            return unit(self.text.run(["text_embeds"], {"input_ids": ids})[0])

    def prototypes(self):
        phrases = []
        for c in CATEGORIES:
            phrases.extend(
                [f"a photo of {QUERIES[c]}", f"a product photo of {ALIASES.get(c, QUERIES[c])}"]
            )
        labels = self.texts(phrases).reshape(len(CATEGORIES), 2, -1)
        return unit(labels.mean(axis=1)), self.texts(GOOD), self.texts(BAD)
