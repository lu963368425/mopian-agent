"""显式安装可选的多路检索权重。服务启动时不下载。"""

import tempfile
from pathlib import Path

import httpx

from app.infrastructure.embedding.multichannel_weights import FILES, verify


def install(root):
    root.mkdir(exist_ok=True, parents=True)
    failed = []
    for name, (url, _) in FILES.items():
        dest = root / name
        if dest.is_file():
            verify(dest)
            continue
        try:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp) / name
                print("下载", name, flush=True)
                with (
                    httpx.stream("GET", url, timeout=150, follow_redirects=True) as src,
                    path.open("wb") as out,
                ):
                    print(src.status_code, src.headers.get("Content-Length"), flush=True)
                    src.raise_for_status()
                    for chunk in src.iter_bytes(1024 * 1024):
                        out.write(chunk)
                verify(path)
                path.replace(dest)
                print("校验通过", name, flush=True)
        except (ValueError, OSError, httpx.HTTPError) as exc:
            print(name, type(exc).__name__, str(exc).split("http")[0][:120], flush=True)
            failed.append(name)
    if failed:
        raise SystemExit("未能安装 " + ", ".join(failed))


if __name__ == "__main__":
    install(Path(__file__).resolve().parents[1] / "runtime/models/multichannel")
