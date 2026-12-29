"""安装指定版本的设计检索模型，支持已经下载的离线目录。"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.infrastructure.embedding.design_embedding import FILES, MODEL, REVISION, ROOT, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path)
    local = parser.parse_args().from_dir
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        for name, digest in FILES.items():
            path = Path(work) / Path(name).name
            if local:
                shutil.copyfile(local / path.name, path)
            else:
                url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
                with urlopen(url, timeout=90) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            check(path, digest)
        for path in Path(work).iterdir():
            path.replace(ROOT / path.name)
    print(f"设计模型校验通过，已安装到 {ROOT}")


if __name__ == "__main__":
    main()
