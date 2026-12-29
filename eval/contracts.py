"""Fail closed on missing or changed evidence before drawing a regression result."""

from pathlib import Path

from .metrics import SPACES, VIEWS, compatible, finite, measure
from .runner import PROFILES, location
from .suite import (
    FILES,
    SNAP,
    SUITE,
    Holdout,
    SQLiteVectorIndex,
    digest,
    load_cases,
    products,
    read,
)


def verify_hits(row, hold, metadata):
    hold.begin(row["case"]["key"])
    seen = hold.seen.copy()
    files = hold.digests.copy()
    for space in SPACES:
        hits = row[space]
        log = row["filters"].get(space)
        if not log and (hits or row["ok"]):
            raise ValueError("缺少检索证据")
        if log and (log["top_k"] != 5 or len(log["ranks"]) != len(hits)):
            raise ValueError("候选数量与执行日志不一致")
        keys, names = set(), set()
        for h in hits:
            i = h["asset"]
            if metadata.get(i) != (space, h["key"], h["category"]):
                raise ValueError("入选图片与冻结图库不匹配")
            finite(h["score"], -2, 2)
            if row["arm"] == "hybrid":
                finite(h["clip_cosine"], -1.001, 1.001)
            origins = hold.origins[i]
            labels = {hold.names[k] for k in origins}
            if (
                not origins
                or origins & (hold.excluded | keys)
                or names & labels
                or hold.duplicate(i, seen, files)
            ):
                raise ValueError("发现同款、同源或重复候选")
            seen.add(i)
            keys.update(origins)
            files.update(hold.files[i])
            names.update(labels)


def check_row(folder, case, arm, checksums):
    target = folder / arm / case["id"]
    path = target / "result.json"
    if checksums.get(str(path.relative_to(folder))) != digest(path):
        raise ValueError("结果文件与封存记录不匹配")
    row = read(path)
    if row["case"] != case or row["arm"] != arm or type(row["ok"]) is not bool:
        raise ValueError("样本、运行策略或状态不匹配")
    if not row["ok"] and not row.get("error"):
        raise ValueError("失败原因缺失")
    if (
        type(row["calls"]) is not int
        or row["calls"] < 0
        or (not row["calls"] and row["cost"] != "0")
    ):
        raise ValueError("费用与调用数不一致")
    measure(row)
    if row["ok"]:
        for view in VIEWS:
            if digest(target / f"{view}.jpg") != row["shots"][view]["sha256"]:
                raise ValueError("成图与测评时不一致")
    return row


def get_run(ref):
    name, arm = ref.split("/")
    if arm not in PROFILES:
        raise ValueError("没有这个检索策略")
    root = location(name)
    manifest = read(root / "manifest.json")
    info = manifest["stamp"]
    if (
        info["schema"] != 1
        or arm not in info["profiles"]
        or info["suite"] != digest(SUITE)
        or not 1 <= info["count"] <= 100
    ):
        raise ValueError("结果与当前测试集不匹配")
    baseline = Path(__file__).parent / "baselines" / f"{name}.json"
    if baseline.is_file():
        stored = read(baseline)
        pos = stored["profiles"].index(ref)
        if (
            stored["manifests"][pos] != manifest
            or digest(root / "complete.json") != stored["evidence_sha256"][pos]
        ):
            raise ValueError("本地运行与 Git 中冻结的基线不一致")
    return root, arm, manifest


def checked_pair(before, after):
    if before == after:
        raise ValueError("请选择两次不同运行或不同策略")
    runs = [get_run(ref) for ref in (before, after)]
    a, b = [r[2]["stamp"] for r in runs]
    compatible(a, b)
    if a["gallery"] != {f: digest(SNAP / f) for f in FILES}:
        raise ValueError("图库或语义缓存已变更")
    index = SQLiteVectorIndex(SNAP)
    hold = Holdout(index, products(index))
    with index.connect() as db:
        metadata = {
            i: (s, k, c)
            for i, s, k, c in db.execute(
                "SELECT id,space,product_id,category FROM media WHERE demo=0"
            )
        }
    cases = load_cases()[: a["count"]]
    for c in cases:
        if digest(SNAP / "queries" / c["id"]) != c["sha256"]:
            raise ValueError("底图与评估集不匹配")
    rows = []
    for folder, arm, _ in runs:
        checksums = read(folder / "complete.json")
        batch = []
        for c in cases:
            row = check_row(folder, c, arm, checksums)
            verify_hits(row, hold, metadata)
            batch.append(row)
        rows.append(batch)
    return runs, rows
