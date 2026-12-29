"""P11 双组配对报告。复用已封存的 P10 交付及相同度量，绝不调用外部服务。"""

import csv
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import fmean

from PIL import Image

from app.application.evaluation.campaign import structure

from .blind import load_blind
from .metrics import VIEWS, measure, pair_delta, summarize
from .p10_report import arm_rows, creative_stats, data_uri
from .suite import RUNS, load_cases, read, save

FOLDERS = (RUNS / "p10" / "p10", RUNS / "p11" / "p11")
OUT = FOLDERS[1].parent / "report"
ROLES = tuple(k for k in VIEWS if k != "white")


def variety(folder):
    # 用两版同尺寸的成图预览。三张非白底图两两比较，取均值。
    values = []
    for view in ROLES:
        with Image.open(folder / f"{view}-small.jpg") as image:
            values.append(structure(image))
    return fmean(1 - max(0, min(1, float(a @ b))) for a, b in combinations(values, 2))


def action(delivery):
    """仅描述含选用或搭配动作的文案数量，没有用它估计购买意向。"""
    if not (text := delivery["copy"].get("feature")):
        return False
    return bool(
        re.search(
            "试色|对照|挑|选|搭|配[上一个套深浅]|合上|扣上|接上|接听|收[拾包行]|插[入上]|装包|带上|拆开|放进|背上|套上|挂在|握住",
            text["headline"] + text["subtitle"],
        )
    )


def validate(board, layouts):
    eligible = [o for o in board["options"] if not o["reasons"]]
    if not board["options"] and not board["selection"]:
        return
    chosen = next((o for o in eligible if o["name"] == board["selection"]), None)
    if not chosen or not eligible or eligible[0]["name"] != "AAA":
        raise ValueError("入选记录不存在或被拦截")
    first = eligible[0]
    high = max(eligible, key=lambda x: x["score"])
    expected = high if high["score"] > first["score"] + 0.25 else first
    if chosen != expected or len({o["name"] for o in board["options"]}) != len(board["options"]):
        raise ValueError("整套选择或记录异常")
    if not board["revised"] and chosen["layouts"] != [layouts[k] for k in ROLES]:
        raise ValueError("入选布局与交付不一致")


def summary(pairs, cards):
    rows = [[p[i][0] for p in pairs] for i in range(2)]
    arms = []
    for i in range(2):
        ds = [p[i][1] for p in pairs]
        arms.append(
            {
                **summarize(rows[i]),
                **creative_stats(ds),
                "variety": fmean(c["arms"][i]["variety"] for c in cards),
                "facts": sum(bool(d["facts"]) for d in ds),
                "actions": sum(action(d) for d in ds),
                "anchors": sum(bool(d["choice"]) for d in ds),
                "errors": [
                    r["case"]["id"] for r in rows[i] if r["identified"] != r["case"]["category"]
                ],
            }
        )
    boards = [p[1][1]["director"] for p in pairs]
    scored = [b for b in boards if b["options"] and not b["revised"]]
    rounds = [
        (b["options"][0], next(o for o in b["options"] if o["name"] == b["selection"]))
        for b in scored
    ]
    return {
        "panel": {
            "combinations": sum(len(b["options"]) for b in boards),
            "scored": len(scored),
            "first": fmean(a["metrics"]["appeal"] for a, _ in rounds) if rounds else None,
            "selected": fmean(b["metrics"]["appeal"] for _, b in rounds) if rounds else None,
        },
        "arms": arms,
        "paired": pair_delta(*rows),
        "changed_copy": sum(c["copyChanged"] for c in cards),
        "changed_feature": sum(c["featureChanged"] for c in cards),
        "white_equal": sum(c["whiteEqual"] for c in cards),
        "compared": sum(len(b["options"]) > 1 for b in boards),
        "options": dict(Counter(len(b["options"]) for b in boards)),
        "choices": dict(Counter(b["selection"] for b in boards)),
        "changed_layout": sum(b["selection"] not in ("", "AAA") for b in boards),
        "tone": dict(Counter(b["tone"] for b in boards)),
        "color_only": sum(
            bool(d["director"]["color"]) and d["facts"] == [d["director"]["color"]]
            for _, (_, d) in pairs
        ),
        "vault": sum(
            any(v.startswith("色面光影") for v in d["selected_layouts"].values())
            for _, (_, d) in pairs
        ),
        "reasons": dict(Counter(r for b in boards for o in b["options"] for r in o["reasons"])),
        "purchase_scene": sum(d["choice"] == "购买情境" for _, (_, d) in pairs),
    }


def build():
    cases = load_cases() + load_blind()
    inputs = [read(f / "inputs.json") for f in FOLDERS]
    if any(inputs[0][k] != inputs[1][k] for k in ("gallery", "suites", "prompt", "vectors")):
        raise ValueError("输入、语料或向量库不同")
    pairs = list(zip(*(arm_rows(f, cases) for f in FOLDERS), strict=True))
    cards, table = [], []
    for pair in pairs:
        (old, prev), (new, cur) = pair
        case = new["case"]
        code = case["id"]
        if prev["source"] != cur["source"] or not all(cur["checks"].values()):
            raise ValueError("实物或文件未通过 " + code)
        board = cur["director"]
        validate(board, cur["selected_layouts"])
        card = {
            "id": code,
            "category": case["category"],
            "director": board,
            "copyChanged": prev["copy"] != cur["copy"],
            "featureChanged": prev["copy"]["feature"] != cur["copy"]["feature"],
            "whiteEqual": old["shots"]["white"]["sha256"] == new["shots"]["white"]["sha256"],
            "arms": [],
        }
        for folder, (row, d) in zip(FOLDERS, pair, strict=True):
            path = folder / code
            values = measure(row)
            v = variety(path)
            card["arms"].append(
                {
                    "values": values,
                    "variety": v,
                    "identified": row["identified"],
                    "facts": d["facts"],
                    "copy": d["copy"],
                    "choice": d["choice"],
                    "images": {k: data_uri(path / f"{k}-small.jpg") for k in VIEWS},
                }
            )
            table.append(
                {
                    "编号": code,
                    "品类": case["category"],
                    "版本": folder.name,
                    "识别": row["identified"],
                    **values,
                    "构图差异": v,
                    "卖点线索": "、".join(d["facts"]),
                    "入选写法": d["choice"],
                    "含选用动作": int(action(d)),
                    "调性": d.get("director", {}).get("tone", ""),
                    "整套入选": d.get("director", {}).get("selection", ""),
                    **{k: " / ".join(d["copy"][k].values()) if d["copy"][k] else "" for k in ROLES},
                }
            )
        cards.append(card)
    stats = {}
    for tag in ("", "P", "B"):
        indices = [i for i, c in enumerate(cards) if c["id"].startswith(tag)]
        stats[tag or "all"] = summary([pairs[i] for i in indices], [cards[i] for i in indices])
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, list(table[0]))
        writer.writeheader()
        for record in table:
            writer.writerow(
                {
                    k: "'" + v
                    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for k, v in record.items()
                }
            )
    save(OUT / "summary.json", stats)
    payload = json.dumps(
        {"stats": stats, "cards": cards}, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    (OUT / "index.html").write_text(
        template.replace('"__P11_PAYLOAD__"', payload), encoding="utf-8"
    )
    for name, s in stats.items():
        print(
            name, s["compared"], s["changed_layout"], s["changed_feature"], s["paired"]["aesthetic"]
        )


if __name__ == "__main__":
    build()
