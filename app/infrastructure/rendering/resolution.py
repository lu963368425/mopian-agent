"""在原图核验之后生成临时显示层。模型仅预测亮度，透明边界和颜色来自原图。"""

import hashlib
import logging
from functools import lru_cache

import numpy as np
from PIL import Image

from app.application.evaluation.scene_quality import is_food
from app.infrastructure.config import ROOT

WEIGHTS = ROOT / "runtime/models/super-resolution/super-resolution-10.onnx"
DIGEST = "85f36ff88cc504a24af5e0602148bc56a8aa09a58eca8c0da2756f3e8186035e"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _session(path, mtime):
    import onnxruntime as ort

    if path.stat().st_size != 240078:
        raise ValueError("超分模型大小异常")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("超分模型校验失败")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    return ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])


def reconstruct(subject, model):
    # 224 固定输入，四周保留 12 像素上下文，避免拼接缝。
    w, h = subject.size
    base = Image.new("RGB", (w, h), "white")
    base.paste(subject, mask=subject.getchannel("A"))
    y = np.asarray(base.convert("L"), dtype=np.float32) / 255
    src = np.pad(y, ((12, 212), (12, 212)), mode="edge")
    prediction = np.empty((3 * h, 3 * w), np.float32)
    for top in range(0, h, 200):
        for left in range(0, w, 200):
            patch = src[top : top + 224, left : left + 224]
            result = model.run(None, {"input": patch[None, None]})[0][0, 0]
            region = prediction[top * 3 : top * 3 + 600, left * 3 : left * 3 + 600]
            region[:] = result[36 : 36 + region.shape[0], 36 : 36 + region.shape[1]]
    if not np.isfinite(prediction).all():
        raise ValueError("亮度异常")
    display = subject.resize((w * 3, h * 3), Image.Resampling.LANCZOS)
    pixels = np.array(display)
    baseline = np.asarray(base.convert("L").resize(display.size, Image.Resampling.LANCZOS))
    delta = np.clip(255 * prediction - baseline, -16, 16)
    delta[pixels[:, :, 3] < 250] = 0
    pixels[:, :, :3] = np.clip(pixels[:, :, :3] + np.rint(delta[:, :, None]), 0, 255)
    enhanced = Image.fromarray(pixels)
    down = enhanced.resize((w, h), Image.Resampling.LANCZOS)
    opaque = np.asarray(subject)[:, :, 3] >= 250
    error = np.abs(np.asarray(down, dtype=np.int16)[:, :, :3] - np.asarray(subject)[:, :, :3])
    if not opaque.any() or error[opaque].mean() > 5:
        raise ValueError("回采样偏差超限")
    return enhanced


def enhance_display(plan, subject):
    if max(subject.size) >= 600 or min(subject.size) < 32 or is_food(plan):
        return subject
    profile = plan.profile
    try:
        model = _session(WEIGHTS, WEIGHTS.stat().st_mtime_ns)
        result = reconstruct(subject, model)
        profile.enhancement = "ESPCN ×3"
    except Exception as exc:  # noqa: BLE001 - 可选推理不能中断制图
        logger.warning("超分降级 %s", type(exc).__name__)
        result = subject
        profile.enhancement = "常规缩放"
    note = f"原主体仅 {subject.width} × {subject.height} px，使用{profile.enhancement}。建议上传高清原片核对细节。"
    if note not in profile.warnings:
        profile.warnings.append(note)
    return result
