"""显式安装固定版本的 SAM 2.1 Tiny ONNX 文件，已有文件仅验证。"""

import tempfile
from pathlib import Path

import httpx

from app.infrastructure.config import ROOT
from app.infrastructure.vision.sam2 import FILES, REPO, REVISION, validate


def install(folder: Path):
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        target = folder / name
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=folder) as staging:
                tmp = Path(staging) / name
                url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/onnx/{name}"
                with (
                    httpx.stream("GET", url, follow_redirects=True, timeout=180) as src,
                    tmp.open("wb") as out,
                ):
                    src.raise_for_status()
                    for chunk in src.iter_bytes():
                        out.write(chunk)
                validate(tmp, digest)
                tmp.replace(target)
        validate(target, digest)
        print("已校验", name)


if __name__ == "__main__":
    install(ROOT / "runtime/models/sam2.1-tiny")
