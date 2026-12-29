"""Versioned ONNX conversions of SigLIP 2 Base, DINOv2 Small and PaddleOCR v5 Mobile."""

import hashlib
from pathlib import Path

SIG = "https://huggingface.co/onnx-community/siglip2-base-patch16-256-ONNX/resolve/d1114256522a37ffa257a0a58017348ab0058db2/"
DINO = "https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/"
PADDLE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/"
FILES = {
    "siglip2.onnx": (
        SIG + "onnx/vision_model_fp16.onnx",
        "fe9ad8020a6d3d98d394c9be8f07064066135fc2f87ec11692de0b677c0ac4db",
    ),
    "dinov2.onnx": (
        DINO + "onnx/model_fp16.onnx",
        "16845e153bbaf3fd1ef8a2154c454940f901f6fe8a80dd4c6c319eaecdb4d2ee",
    ),
    "det.onnx": (
        PADDLE + "det/ch_PP-OCRv5_det_mobile.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    ),
    "rec.onnx": (
        PADDLE + "rec/ch_PP-OCRv5_rec_mobile.onnx",
        "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    ),
    "tokenizer.json": (
        SIG + "tokenizer.json",
        "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    ),
    "text.onnx": (
        SIG + "onnx/text_model_int8.onnx",
        "6f59b39d880c413042314b79302b74d0dd93b273caf8fbfdb1eb2df61a7fefd4",
    ),
}


def verify(path: Path):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != FILES[path.name][1]:
            raise ValueError(f"模型校验失败 {path.name}")
