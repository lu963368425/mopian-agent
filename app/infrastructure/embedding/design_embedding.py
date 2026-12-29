"""本地中文设计向量。仅加载经过校验的 ONNX 权重，无运行时下载。"""

import hashlib
from pathlib import Path

import numpy as np

from app.application.harness.trace import measured
from app.infrastructure.inference.client import bind

ROOT = Path(__file__).resolve().parents[3] / "runtime/models/design-bge-small-zh"
MODEL = "Xenova/bge-small-zh-v1.5"
REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
FILES = {
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
}


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"设计模型校验失败 {path.name}")


class DesignEncoder:
    version = f"{MODEL}@{REVISION[:12]}:int8-cls512-v1"

    def __init__(self, root=ROOT):
        self.remote = bind("design", root, type(self))
        if self.remote:
            return
        for name, digest in FILES.items():
            check(root / Path(name).name, digest)
        from tokenizers import Tokenizer

        from app.infrastructure.embedding.clip_model import session

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0)
        self.model = session(root / "model_quantized.onnx")

    @measured("local.design_embedding")
    def encode(self, texts):
        if self.remote:
            return self.remote("design", texts)
        chunks = []
        for start in range(0, len(texts), 12):
            tokens = self.tokenizer.encode_batch(texts[start : start + 12])
            inputs = {
                name: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
                for name, attr in (
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                )
            }
            hidden = self.model.run(["last_hidden_state"], inputs)[0]
            chunks.append(hidden[:, 0, :].copy())
        vectors = np.vstack(chunks).astype(np.float32)
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        if vectors.shape != (len(texts), 512) or not np.isfinite(norm).all() or (norm < 1e-6).any():
            raise ValueError("设计向量无效")
        return vectors / norm
