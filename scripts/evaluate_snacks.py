"""用两批拼多多零食主图逐款留出复测。人工标签只用于事后计分。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.application.retrieval.library import VisualLibrary
from app.composition import Studio
from app.domain.catalog.catalog import ProductRecord
from app.infrastructure.config import ROOT, Settings
from app.infrastructure.embedding.visual_encoder import VisualEncoder
from app.infrastructure.vector.semantic_index import SemanticIndex
from scripts.evaluate_retrieval import Holdout, run


def evaluate(output: Path, data: Path, number: int | None = None):
    products = {}
    folders = {}
    for name in ("catalog-preview-03", "pdd-snacks-01", "pdd-snacks-02"):
        folder = data / name
        for line in (folder / "products.jsonl").read_text(encoding="utf8").splitlines():
            product = ProductRecord.model_validate_json(line)
            products[product.key] = product
            folders[product.key] = folder
    holdout = Holdout(SemanticIndex(data, data / "models/clip-b32"), products)
    samples = {r[0]: r for r in holdout.candidates["小零食"]}
    keys = [k for k, p in products.items() if p.category == "小零食" and p.platform == "pdd"]
    if not keys or not set(keys).issubset(samples):
        raise ValueError("商品快照和主体索引不一致")
    if number is not None and not 1 <= number <= len(keys):
        raise ValueError("样本序号超出范围")
    with TemporaryDirectory(prefix="snacks-") as scratch, output.open("x", encoding="utf8") as f:
        studio = Studio(
            Settings(data=Path(scratch)),
            library=VisualLibrary(holdout, VisualEncoder(data / "vision")),
        )
        for n, key in enumerate(keys, 1):
            if number is not None and n != number:
                continue
            sample = ("小零食", n, *samples[key])
            with TemporaryDirectory(dir=scratch) as work:
                record = run(studio, holdout, folders[key], sample, Path(work))
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
            if n % 10 == 0 or n == len(keys):
                print(n, "/", len(keys), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "runtime")
    parser.add_argument("--number", type=int, help="仅复核指定序号的底图，序号从 1 开始")
    args = parser.parse_args()
    evaluate(args.output, args.data, args.number)
