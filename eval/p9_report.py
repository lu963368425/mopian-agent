"""离线读取同一张底图的两次执行记录，生成可独立打开的对比报告。"""

import base64
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .suite import RUNS, read, save

ROOT = RUNS / "p9"
SHOTS = ("scene", "white", "feature", "detail")
FIELDS = (
    "inspect_product",
    "search_subjects",
    "search_designs",
    "analyze_references",
    "create_product_set",
)


def uri(file):
    kind = "image/jpeg" if file.suffix == ".jpg" else "image/png"
    return f"data:{kind};base64," + base64.b64encode(file.read_bytes()).decode("ascii")


def measure(folder, bounds):
    """在同一白底主体区域测量不透明像素的中心差分，另记回采样偏差。"""
    with Image.open(folder / "white.jpg") as photo, Image.open(folder / "cutout.png") as source:
        assert photo.size == (1600, 1600)
        patch = photo.crop(bounds)
        original = source.convert("RGBA")
        photo.crop((390, 6, 790, 406)).save(folder / "tip.png")
    gy, gx = np.gradient(np.asarray(patch.convert("L"), dtype=float))
    mask = np.asarray(original.getchannel("A").resize(patch.size)) >= 250
    keep = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    rms = np.sqrt(np.mean((gx**2 + gy**2)[1:-1, 1:-1][keep]))
    base = Image.new("RGB", original.size, "white")
    base.paste(original, mask=original.getchannel("A"))
    down = patch.resize(original.size, Image.Resampling.LANCZOS)
    mae = np.abs(np.asarray(down, dtype=float) - np.asarray(base)).mean()
    return round(float(rms), 3), round(float(mae), 3)


def record(side):
    folder = ROOT / side
    plan, trace = read(folder / "plan.json"), read(folder / "trace.json")
    if trace["state"] != "done":
        raise ValueError("任务未正常完成")
    audit = trace["execution"]
    steps = {e["name"]: e for e in trace["events"] if e["type"] == "TOOL_CALL_RESULT"}
    if len(steps) != 5 or any(name not in steps for name in FIELDS):
        raise ValueError("工具链发生变化，请重新确认耗时口径")
    bounds = plan["checks"]["white"]["bounds"]
    rms, mae = measure(folder, bounds)
    timings = [steps[k]["elapsed_ms"] / 1000 for k in FIELDS]
    refs = [s["title"] for s in plan["references"]["samples"]]
    sales = plan["marketing"]["selling"]
    return {
        "steps": timings,
        "time": round(sum(timings), 3),
        "category": steps["inspect_product"]["detail"],
        "rms": rms,
        "mae": mae,
        "cost": audit["cost_cny"],
        "unpriced": audit["unpriced"],
        "requests": audit["requests"],
        "tokens": audit["confirmed_tokens"],
        "bounds": bounds,
        "busy": sum(c["http_status"] == 429 for c in audit["calls"]),
        "background": sum(c["elapsed_ms"] for c in audit["calls"] if c["operation"] == "image")
        / 1000,
        "choice": sales["choice"],
        "reviewer": sales["reviewer"],
        "evidence": sales["process"],
        "review": plan["review"]["status"],
        "source": plan["source"]["upload_sha256"],
        "cutout": plan["source"]["cutout_sha256"],
        "copy": {s["kind"]: s["text"] for s in plan["shots"]},
        "references": refs,
        "shots": {s: uri(folder / (s + ".jpg")) for s in SHOTS},
        "tip": uri(folder / "tip.png"),
        "refs": [uri(folder / f"reference-{i}.jpg") for i in range(len(refs))],
    }


def main():
    dest = ROOT / "report"
    dest.mkdir(exist_ok=True)
    left, right = rows = [record(x) for x in ("before", "after")]
    if (
        left["bounds"] != right["bounds"]
        or len({row[key] for row in rows for key in ("source", "cutout")}) != 1
    ):
        raise ValueError("同图或取景范围不一致")
    data = {
        "runs": rows,
        "trial": read(ROOT / "after/trial.json"),
        "input": uri(ROOT / "before/cutout.png"),
    }
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
    (dest / "index.html").write_text(template.replace("__P9DATA__", payload), encoding="utf-8")
    save(
        dest / "metrics.json",
        [{k: v for k, v in r.items() if k not in {"refs", "tip", "shots"}} for r in rows],
    )
    with ZipFile(dest / "lipstick-p9.zip", "w") as z:
        for key in SHOTS:
            z.write(ROOT / "after" / f"{key}.jpg", f"{key}.jpg")
    print([(r["time"], r["rms"], r["mae"]) for r in rows])


if __name__ == "__main__":
    main()
