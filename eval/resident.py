"""Re-run the same two frozen retrieval suites, preserving the original RRF arm."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier
from time import perf_counter

import numpy as np
from PIL import Image

from app.infrastructure.embedding.clip_model import ClipModel
from app.infrastructure.embedding.multichannel import VisualPair
from app.infrastructure.inference.client import MODELS
from app.infrastructure.inference.host import Host

from .blind import BlindHoldout, load_blind
from .contracts import verify_hits
from .multichannel import EXPANDED, OUTPUT, identity, run
from .multichannel_report import overview, totals
from .suite import RUNS, Holdout, SQLiteVectorIndex, digest, load_cases, products, read, save


def concurrent_probe(host):
    images = []
    for case in load_cases()[:4]:
        with Image.open(EXPANDED / "queries" / case["id"]) as pic:
            images.append(pic.convert("RGB").resize((257, 257)))
    evidence = {}
    for op, cls, path in [("clip", ClipModel, "clip-b32"), ("pair", VisualPair, "multichannel")]:
        model = cls(MODELS / path)
        barrier = Barrier(4)

        def encode(pic, barrier=barrier, model=model):
            barrier.wait(5)
            result = model.images([pic])
            return np.concatenate(result, axis=1) if isinstance(result, tuple) else result

        samples = []
        matrices = []
        for group in (images, list(reversed(images))):
            t = perf_counter()
            with ThreadPoolExecutor(max_workers=4) as pool:
                matrices.append(np.vstack(list(pool.map(encode, group))))
            samples.append(round((perf_counter() - t) * 1000, 2))
        if (
            model.remote.fallback
            or not np.allclose(matrices[0], matrices[1][::-1])
            or len(np.unique(matrices[0], axis=0)) != 4
        ):
            raise RuntimeError("并发结果未按请求对应")
        evidence[op] = samples
    stats = host.stats()
    if (
        not stats["counters"].get("cross_request_forwards")
        or stats["counters"].get("image_hits", 0) < 8
    ):
        raise RuntimeError("未实测到跨请求批处理与特征命中")
    return {"probe_ms": evidence, "stats": stats}


def compare(folder):
    old = OUTPUT / "rrf"
    stamp = identity()
    index = SQLiteVectorIndex(EXPANDED)
    with index.connect() as db:
        metadata = {
            i: (s, k, c)
            for i, s, k, c in db.execute(
                "SELECT id,space,product_id,category FROM media WHERE demo=0"
            )
        }
    manifests = [read(arm / "manifest.json") for arm in (old, folder)]
    if not all(m["inputs"] == stamp for m in manifests):
        raise ValueError("回归输入与 RRF 基线不一致")
    result = {"suites": stamp["suites"], "records": [], "summary": {}}
    for tag, cases, cls in [("P", load_cases(), Holdout), ("B", load_blind(), BlindHoldout)]:
        hold = cls(index, products(index))
        records = [[], []]
        for case in cases:
            ident = case["id"]
            item = {"id": ident, "category": case["category"]}
            for num, arm in enumerate((old, folder)):
                path = arm / (ident + ".json")
                if digest(path) != manifests[num]["rows"][ident]:
                    raise ValueError("结果指纹不符")
                row = read(path)
                if row["case"] != case or not row["ok"] or row["ocr_terms"] is None:
                    raise ValueError("缺失或回退")
                verify_hits(row, hold, metadata)
                records[num].append(row)
                item[("before", "after")[num]] = {
                    **totals(row),
                    "label": row["identified"],
                    "seconds": round(sum(row["steps"].values()), 4),
                }
            for space in ("subject", "design"):
                item[space + "_same"] = [
                    r[-1][space] and [h["asset"] for h in r[-1][space]] for r in records
                ]
                item[space + "_same"] = item[space + "_same"][0] == item[space + "_same"][1]
            result["records"].append(item)
        result["summary"][tag] = [overview(rows) for rows in records]
    return result


def main():
    out = RUNS / ("resident-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir()
    print(out, flush=True)
    with Host() as host:
        run("rrf", destination=out, local_socket=host.path)
        stats = host.stats()
        print(stats, flush=True)
        if any(
            stats["counters"].get("loads_" + k) != 1 for k in ("clip", "pair", "ocr", "sig_text")
        ) or stats["counters"].get("errors"):
            raise ValueError("模型未复用或推理失败")
        proof = concurrent_probe(host)
    data = compare(out)
    data.update(inference=stats, probe=proof)
    save(out / "summary.json", data)
    print(data["summary"], proof)


if __name__ == "__main__":
    main()
