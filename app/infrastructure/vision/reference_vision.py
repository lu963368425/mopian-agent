"""参考图只在本机比较，未安装 Vision 时由应用层做像素分析。"""

import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps


def inspect_gallery(binary: Path, subject: Image.Image, images: list[Image.Image]):
    if not binary.is_file() or not images:
        return [{} for _ in images]
    with tempfile.TemporaryDirectory(prefix="mopian-reference-") as tmp:
        names = []
        origin = ImageOps.contain(subject, (512, 512), Image.Resampling.LANCZOS)
        flat = Image.new("RGB", (600, 600), "white")
        flat.paste(
            origin, ((600 - origin.width) // 2, (600 - origin.height) // 2), origin.getchannel("A")
        )
        for i, picture in enumerate([flat, *images]):
            names.append(str(Path(tmp) / f"{i}.jpg"))
            picture.save(names[-1], "JPEG", quality=93)
        try:
            out = subprocess.run(
                [str(binary), "--study", *names],
                capture_output=True,
                check=True,
                timeout=max(16, 2 * len(images)),
            )
            rows = json.loads(out.stdout)
            if (
                isinstance(rows, list)
                and len(rows) == len(images)
                and all(isinstance(r, dict) for r in rows)
            ):
                return rows
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return [{} for _ in images]


def read_package(binary: Path, photo: Image.Image) -> str:
    """仅在本机判断品类和校验包装短句，不向上游暴露原始 OCR 文本。"""
    if not binary.is_file():
        return ""
    try:
        with tempfile.TemporaryDirectory(prefix="mopian-label-") as work:
            name = Path(work) / "product.png"
            image = photo.copy()
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            image.save(name)
            result = subprocess.run(
                [str(binary), "--package", str(name)], capture_output=True, check=True, timeout=10
            )
            lines = json.loads(result.stdout)
            if isinstance(lines, list) and all(isinstance(x, str) for x in lines):
                return " ".join(dict.fromkeys(lines))
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    return ""
