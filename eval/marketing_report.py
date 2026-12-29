"""Compare the delivered JPGs and archived copy, independently of the planning scores."""

import argparse
import json
import re
import statistics
from pathlib import Path
from shutil import copyfile

from scripts import report_bundle

from .blind import load_blind
from .marketing import BASE, CONTEXTS
from .suite import RUNS, digest, read, save

ROLES = ("scene", "feature", "detail")
NOTES = {
    "B029": "底图中主要是人物，未看到清楚的键盘。品类标签一致仍需核对实物。",
    "B041": "原图自带促销条。新增文案的检查不涵盖原图已有的价格与文字。",
    "B027": "底图自带卖价信息，发布前核对原图。",
    "B011": "底图自带促销文字，发布前核对原图。",
    "B010": "包装文字识别到自带线。发布前核对线材与设备是否匹配。",
    "B031": "包装文字识别到自带线。发布前核对线材与设备是否匹配。",
}


def normalize(text):
    return re.sub(r"[\W_]+", "", text)


def collect(folder, baseline=BASE):
    rows = []
    for case in load_blind():
        key = case["id"]
        new = folder / key
        campaign = read(new / "marketing.json")
        if not campaign["ranked"] or campaign["strategy"]["groups"] != len(campaign["ranked"]):
            raise ValueError("未记录候选")
        notes = []
        row = dict(id=key, category=case["category"], **campaign)
        retrieval = {}
        for version, root in (("old", baseline), ("new", folder)):
            path = root / key
            raw = read(path / "result.json")
            copy = read(path / "copy.json")
            profile = read(path / "profile.json")
            if raw["case"] != case or not raw["ok"] or raw["calls"] or copy["white"] is not None:
                raise ValueError("输入不配对或存在外部请求 " + key)
            for kind in (*ROLES, "white"):
                if digest(path / (kind + ".jpg")) != raw["shots"][kind]["sha256"]:
                    raise ValueError("文件与归档不一致 " + key + kind)
            retrieval[version] = {k: raw[k] for k in ("identified", "subject", "design")}
            labels = {
                normalize(s) for s in (profile["name"], profile["category"], case["category"]) if s
            }
            count = sum(any(normalize(t) in labels for t in copy[k].values() if t) for k in ROLES)
            row[version] = {
                "copy": copy,
                "names": count,
                "category": raw["identified"],
                "white": raw["shots"]["white"]["sha256"],
                "ad": statistics.mean(raw["shots"][k]["ad"] for k in ROLES),
                "elapsed": raw["elapsed"],
            }
        row["same_retrieval"] = retrieval["old"] == retrieval["new"]
        if row["new"]["category"] != case["category"]:
            notes.append(
                "品类待核对，标注为" + case["category"] + "，识别为" + row["new"]["category"] + "。"
            )
        if campaign["strategy"]["basis"] == "用途待核对":
            notes.append("用途证据不足，已停用品类卖点和广告案例。")
        if key in NOTES:
            notes.append(NOTES[key])
        row["notes"] = notes
        row["applied"] = all(
            row["new"]["copy"][k] == campaign["ranked"][0]["copy"][k] for k in ROLES
        )
        row["changes"] = [k for k in ROLES if row["new"]["copy"][k] != row["old"]["copy"][k]]
        rows.append(row)
    return rows


def measure(rows, version):
    arms = [r[version] for r in rows]
    sets = [tuple(normalize(a["copy"][k]["headline"]) for k in ROLES) for a in arms]
    return {
        "unique_sets": len(set(sets)),
        "unique_headlines": len({line for titles in sets for line in titles}),
        "names": sum(a["names"] for a in arms),
        "inside": sum(len(set(titles)) < 3 for titles in sets),
        "ad": round(statistics.mean(a["ad"] for a in arms), 3),
        "median_s": round(statistics.median(a["elapsed"] for a in arms), 2),
    }


def audience_cases(folder, contexts):
    if not contexts:
        return {}
    stamp = read(contexts / "manifest.json")["stamp"]
    manifest = read(folder / "manifest.json")
    prompts = stamp.pop("prompts", None)
    if stamp != manifest["stamp"] or prompts != {
        k: manifest["prompt"] + q for k, q in CONTEXTS.items()
    }:
        raise ValueError("人群对照需要使用同版代码、图库与指定需求")
    extra = {}
    for key, prompt in CONTEXTS.items():
        a, b = read(folder / key / "result.json"), read(contexts / key / "result.json")
        record = read(contexts / key / "marketing.json")
        if not b["ok"] or b["calls"] or b["case"] != a["case"]:
            raise ValueError("情境对照输入不一致 " + key)
        if a["identified"] != b["identified"] or any(
            not a[t] or [r["asset"] for r in a[t]] != [r["asset"] for r in b[t]]
            for t in ("subject", "design")
        ):
            raise ValueError("需求变化影响参考图排序 " + key)
        dest = folder / "contexts" / key
        dest.mkdir(exist_ok=True, parents=True)
        kind = "feature" if key == "B004" else "scene"
        path = contexts / key / (kind + ".jpg")
        if digest(path) != b["shots"][kind]["sha256"] or not record["safety"][kind]:
            raise ValueError("情境成图校验失败 " + key)
        copy = read(contexts / key / "copy.json")
        if copy[kind] != record["ranked"][0]["copy"][kind]:
            raise ValueError("情境文案未落图 " + key)
        copyfile(path, dest / path.name)
        extra[key] = {"kind": kind, "prompt": prompt, "copy": copy, "strategy": record["strategy"]}
    return extra


def online_results(path):
    if path is None:
        return []
    results = []
    for case in load_blind():
        key = case["id"]
        receipt = path / (key + ".json")
        if not receipt.exists():
            continue
        data = read(receipt)
        audit = data["audit"]
        strategy = data["strategy"]
        if (
            data["id"] != key
            or data["sha256"] != case["sha256"]
            or data["model"] != "glm-4.6v-flash"
            or audit["images"]
            or audit["requests"] != 1
            or len(audit["calls"]) != 1
            or audit["calls"][0]["operation"] != "copywriting"
        ):
            raise ValueError("额外验证与样本或授权范围不符 " + key)
        call = audit["calls"][0]
        results.append(
            {
                "id": key,
                "category": case["category"],
                "model": data["model"],
                "status": call["http_status"],
                "error": call["error"],
                "tokens": call["total_tokens"],
                "elapsed_ms": call["elapsed_ms"],
                "outcome": strategy["copy_model"],
                "selected": strategy["selected"],
                "rejected": strategy["rejections"],
                "written": data["ranked"][0]["written"],
            }
        )
    if {r["id"] for r in results} != {"B002", "B004", "B026"}:
        raise ValueError("额外验证需要三条原始回执")
    return results


def campaign_data(folder, baseline, rows, stats, online):
    from app.application.retrieval.ad_cases import FILE, library

    current, previous = [read(f / "manifest.json") for f in (folder, baseline)]
    if (
        current["prompt"] != previous["prompt"]
        or any(
            current["stamp"].get(k) != v
            for k, v in previous["stamp"].items()
            if k.startswith("eval/")
        )
        or current["stamp"]["knowledge/ad_cases.json"] != digest(FILE)
    ):
        raise ValueError("复测需求、样本、检索快照或案例库不匹配")
    sources = {
        c.id: c.model_dump(include={"category", "brand", "page", "excerpt", "move"})
        for c in library()
    }
    for r in rows:
        if any(k not in sources for k in r["strategy"]["cases"]):
            raise ValueError("无法溯源的案例")
        for g in r["ranked"]:
            if g["case_id"] and g["case_id"] not in r["strategy"]["cases"]:
                raise ValueError("候选使用了未召回的案例")
            if sum(g["review"].values()) != g["scores"].get("独立评审", 0):
                raise ValueError("评审分不匹配")
    for v in ("old", "new"):
        stats[v]["feature_titles"] = len(
            {normalize(r[v]["copy"]["feature"]["headline"]) for r in rows}
        )
    stats.update(
        cases=len(sources),
        brands=len({c["brand"] for c in sources.values()}),
        recalled=sum(bool(r["strategy"]["cases"]) for r in rows),
        selected_cases=sum(bool(r["ranked"][0]["case_id"]) for r in rows),
        review_swaps=sum(r["strategy"]["review_changed"] for r in rows),
        photo_cues=sum(bool(r["strategy"]["cue"]) for r in rows),
        feature_changes=sum("feature" in r["changes"] for r in rows),
        products_changed=sum(bool(r["changes"]) for r in rows),
        live=online_results(online),
    )
    return sources


def build(folder, contexts=None, *, campaigns=False, online=None, bundle=False):
    baseline = RUNS / "marketing-release" if campaigns else BASE
    rows = collect(folder, baseline)
    extra = audience_cases(folder, contexts)
    stats = {v: measure(rows, v) for v in ("old", "new")}
    stats.update(
        {
            "count": len(rows),
            "groups": sum(len(r["ranked"]) for r in rows),
            "same_retrieval": sum(r["same_retrieval"] for r in rows),
            "same_white": sum(r["old"]["white"] == r["new"]["white"] for r in rows),
            "changed": sum(len(r["changes"]) for r in rows),
            "mismatched": [r["id"] for r in rows if r["new"]["category"] != r["category"]],
            "all_roles_applied": sum(r["applied"] for r in rows),
            "safe": sum(sum(r["safety"].values()) for r in rows),
        }
    )
    ads = campaign_data(folder, baseline, rows, stats, online) if campaigns else {}
    save(folder / "summary.json", stats)
    save(folder / "compare.json", rows)
    template = Path(__file__).with_name("marketing.html").read_text("utf-8")
    context = json.dumps(
        {"stats": stats, "rows": rows, "extra": extra, "ads": ads, "baseline": baseline.name},
        ensure_ascii=False,
    ).replace("<", r"\u003c")
    page = template.replace("/*DATA*/", context)
    (folder / "report.html").write_text(page, "utf-8")
    if bundle:
        files = report_bundle.members(
            folder, baseline, [r["id"] for r in rows], {k: v["kind"] for k, v in extra.items()}
        )
        print(
            report_bundle.export(
                report_bundle.ROOT / "runtime/exports" / f"{folder.name}.zip", files
            )
        )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--contexts")
    cli.add_argument("--campaigns", action="store_true")
    cli.add_argument("--zip", action="store_true", help="同时导出完整离线包至 runtime/exports")
    cli.add_argument("--live-receipts", action="store_true", help="仅读取已有回执，不发起请求")
    args = cli.parse_args()
    if args.live_receipts and not args.campaigns:
        cli.error("请一并指定 --campaigns")
    if not all(v.replace("-", "").isalnum() for v in (args.name, args.contexts or "none")):
        cli.error("运行目录名称不合法")
    build(
        RUNS / args.name,
        RUNS / args.contexts if args.contexts else None,
        campaigns=args.campaigns,
        bundle=args.zip,
        online=RUNS / "ad-flash-three" if args.live_receipts else None,
    )
