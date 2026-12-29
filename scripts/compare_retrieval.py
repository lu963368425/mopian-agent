"""Replay exclusions, compare paired tool logs and export a local, offline review page."""

import argparse
import base64
import csv
import io
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from PIL import Image

from scripts.evaluate_retrieval import ROOT, Holdout, ProductRecord, SQLiteVectorIndex

SPACES = {"subject": "主体", "design": "设计"}
GRADES = {"subject": ["不符", "近似", "相似"], "design": ["不适用", "局部借鉴", "可借鉴"]}
METHODS = ["优化前", "优化后"]


def write_csv(path, header, rows):
    def safe(x):
        return "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")) else x

    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        for row in rows:
            if len(row) != len(header):
                raise ValueError("导出列数不一致")
            writer.writerow(map(safe, row))


def load(folder):
    notes = {}
    review = folder / "review.tsv"
    if review.is_file():
        for line in review.read_text().splitlines():
            cat, name, score, why, quality, detail = line.split("\t")
            notes[cat] = {"name": name}
            for t, grades, text in (("subject", score, why), ("design", quality, detail)):
                notes[cat][t] = list(
                    zip(map(int, grades.strip("-")), text.strip("-").split(), strict=True)
                )
    return [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()], notes


def verify_hits(hd, hits, t):
    names = set()
    seen = set()
    if len(hits) > 5 or any(a["score"] < b["score"] for a, b in pairwise(hits)):
        raise ValueError("返回条数或顺序异常")
    for h in hits:
        ident = h["asset"]
        source = hd.origins[ident]
        titles = {hd.names[k] for k in source}
        if (
            h["key"] not in source
            or hd.products[h["key"]].category != h["category"]
            or not ident.startswith(f"market:{t}:")
            or source & (hd.excluded | seen)
            or titles & names
            or hd.duplicate(ident, hd.seen, hd.digests)
        ):
            raise ValueError(f"来源冲突、重复或引用了查询商品 {ident}")
        hd.seen.add(ident)
        hd.digests.update(hd.files[ident])
        seen.update(source)
        names.update(titles)


def compare(snapshot, before, after):
    runs, notes = zip(load(before), load(after), strict=True)
    products = {
        p.key: p
        for p in map(
            ProductRecord.model_validate_json,
            (snapshot / "products.jsonl").read_text().splitlines(),
        )
    }
    index = SQLiteVectorIndex(ROOT / "runtime")
    hd = Holdout(index, products)
    with index.connect() as db:
        assets = dict(db.execute("SELECT id,jpeg FROM media WHERE demo=0"))
    records = []
    cases = []
    refs = {}

    def picture(ident):
        return refs.setdefault(ident, len(refs))

    for pair in zip(*runs, strict=True):
        a, b = pair
        if any(a[k] != b[k] for k in ("category", "n", "ref", "query", "query_asset", "review")):
            raise ValueError("两轮底图样本不一致")
        key, cat = a["query"], a["category"]
        if products[key].category != cat:
            raise ValueError("样本标签不一致")
        assets[key] = (snapshot / a["ref"]).read_bytes()
        case = {
            "q": picture(key),
            "c": cat,
            "n": a["n"],
            "k": key,
            "name": "",
            "pred": [],
            "kind": b["profile"].get("细分品类", ""),
            "basis": b["profile"].get("细分依据", ""),
            "subject": [],
            "design": [],
        }
        for method, r in enumerate(pair):
            hd.begin(key)
            prediction = r["profile"]["品类"]
            case["pred"].append(prediction)
            note = notes[method].get(cat) if a["review"] else None
            if note:
                case["name"] = note["name"]
            for t, name in SPACES.items():
                hits = r[t]
                verify_hits(hd, hits, t)
                if note and len(note[t]) != len(hits):
                    raise ValueError(f"复核数量不一致 {cat} {name}")
                top = []
                for i in range(5):
                    base = [
                        cat,
                        r["n"],
                        key,
                        products[key].title,
                        METHODS[method],
                        prediction,
                        name,
                        i + 1,
                    ]
                    if i >= len(hits):
                        records.append(base + [""] * 7 + [0, "空位", "", "", "", "", "", ""])
                        continue
                    h = hits[i]
                    k = h["key"]
                    grade, why = note[t][i] if note else (-1, "")
                    verdict = GRADES[t][grade] if grade >= 0 else ""
                    pos = r["tools"][t]["ranks"][i]
                    quality = h.get("design_quality")
                    aesthetic = round(100 * quality, 1) if quality is not None else ""
                    top.append([picture(h["asset"]), h["category"], verdict, why, k, aesthetic])
                    records.append(
                        base
                        + [
                            pos,
                            k,
                            products[k].title,
                            h["category"],
                            h["score"] if h.get("clip_cosine") is None else "",
                            h.get("clip_cosine", ""),
                            h["score"] if h.get("clip_cosine") is not None else "",
                            int(h["category"] == cat),
                            verdict,
                            why,
                            h["asset"],
                            products[k].source,
                            r["profile"].get("细分品类", ""),
                            r["profile"].get("细分依据", ""),
                            aesthetic,
                        ]
                    )
                case[t].append(top)
        cases.append(case)
    if len({c["k"] for c in cases}) != 100 or Counter(c["c"] for c in cases) != Counter(
        {k: 5 for k in hd.candidates}
    ):
        raise ValueError("预期 20 类各 5 张")
    write_csv(
        after / "Top5前后对比.csv",
        [
            "底图品类",
            "类内编号",
            "底图编号",
            "底图商品",
            "版本",
            "工具识别",
            "检索库",
            "去重后排名",
            "原始排名",
            "结果编号",
            "结果商品",
            "结果品类",
            "旧版视觉余弦",
            "CLIP余弦",
            "融合分",
            "来源同类",
            "逐图复核",
            "理由",
            "素材编号",
            "原始来源",
            "查询细分品类",
            "细分依据",
            "设计美学分_100",
        ],
        records,
    )
    header = ["品类", "底图数", "各库位置", "识别正确_前", "识别正确_后"]
    for name in SPACES.values():
        header.extend(
            name + x
            for x in [
                "同类_前",
                "同类_后",
                "返回数_前",
                "返回数_后",
                "改善",
                "持平",
                "下降",
                "复核高档_前",
                "复核高档_后",
            ]
        )
    stats = []
    for category in ["全部", *sorted(hd.candidates)]:
        rows = [c for c in cases if category in ("全部", c["c"])]
        row = [category, len(rows), len(rows) * 5]
        row.extend(sum(c["pred"][m] == c["c"] for c in rows) for m in range(2))
        for t in SPACES:
            counts = [[sum(hit[1] == c["c"] for hit in group) for group in c[t]] for c in rows]
            row.extend(map(sum, zip(*counts, strict=True)))
            row.extend(sum(len(c[t][m]) for c in rows) for m in range(2))
            row.extend(sum((y > x) - (y < x) == v for x, y in counts) for v in (1, 0, -1))
            row.extend(
                sum(hit[2] == GRADES[t][2] for c in rows for hit in c[t][m]) if notes[m] else ""
                for m in range(2)
            )
        stats.append(row)
    write_csv(after / "分品类对比.csv", header, stats)
    print(dict(zip(header, stats[0], strict=True)))
    for t in SPACES:
        print(t, [Counter(h[2] for c in cases for h in c[t][m] if h[2]) for m in range(2)])
    return {"rows": cases, "stats": stats}, [assets[k] for k in refs]


def thumbnail(raw, size=320, quality=78):
    with Image.open(io.BytesIO(raw)) as src:
        src.thumbnail((size, size), Image.Resampling.LANCZOS)
        fp = io.BytesIO()
        src.save(fp, "WEBP", quality=quality, method=4)
        return base64.b64encode(fp.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "before", "after"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data, images = compare(args.snapshot, args.before, args.after)
    data["pics"] = [thumbnail(raw) for raw in images]
    template = Path(__file__).with_name("retrieval_report.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (args.after / "index.html").write_text(template.replace("/*DATA*/null", payload))


if __name__ == "__main__":
    main()
