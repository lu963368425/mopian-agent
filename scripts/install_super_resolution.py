"""显式安装校验过的 ESPCN 权重，运行时不连接下载站。"""

import hashlib
import tempfile
from pathlib import Path

import httpx

from app.infrastructure.rendering.resolution import DIGEST, WEIGHTS

URL = (
    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
    "super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx"
)


def verify(path):
    if path.stat().st_size != 240078 or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("超分模型未通过校验")


def install():
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as staging:
            temp = Path(staging) / WEIGHTS.name
            with httpx.stream("GET", URL, timeout=60) as response, temp.open("xb") as output:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    if output.tell() + len(chunk) > 240078:
                        raise ValueError("超分模型响应超过预期")
                    output.write(chunk)
            verify(temp)
            WEIGHTS.hardlink_to(temp)
    verify(WEIGHTS)


if __name__ == "__main__":
    install()
    print("ESPCN ×3 校验通过")
