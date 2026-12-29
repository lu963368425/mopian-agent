"""可选的本机 OCR 预处理，只保存行数、字符数及售后/优惠词命中标记。"""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from app.application.retrieval.design_quality import ocr_summary
from app.infrastructure.config import ROOT, Settings
from app.infrastructure.vector.vector_index import SQLiteVectorIndex
from app.infrastructure.vision.reference_vision import inspect_gallery


def run(data: Path):
    path = data / "design-ocr-v1.json"
    saved = json.loads(path.read_text()) if path.is_file() else {}
    with SQLiteVectorIndex(data).connect() as db:
        pictures = {
            hashlib.sha256(b).hexdigest(): b
            for (b,) in db.execute(
                "SELECT jpeg FROM media WHERE space='design' AND demo=0 ORDER BY id"
            )
        }
    jobs = [k for k in pictures if k not in saved]
    for pos in range(0, len(jobs), 12):
        keys = jobs[pos : pos + 12]
        images = [Image.open(io.BytesIO(pictures[k])).convert("RGB") for k in keys]
        info = inspect_gallery(ROOT / "runtime/vision", images[0].convert("RGBA"), images)
        if not any("lines" in r for r in info):
            raise RuntimeError("Apple Vision OCR 不可用，本批未记录，下次可续跑。")
        for k, item in zip(keys, info, strict=True):
            if "lines" in item:
                saved[k] = ocr_summary(item)
        with NamedTemporaryFile("w", dir=data, delete=False) as f:
            json.dump(saved, f)
        os.replace(f.name, path)
        print(len(pictures.keys() & saved.keys()), "/", len(pictures), flush=True)


if __name__ == "__main__":
    run(Settings.load().data)
