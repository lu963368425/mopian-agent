"""Compare P12 and P13 from the same entry point, with per-role observation checks."""

from collections import Counter

from app.application.agents.react import PROBES
from app.application.prompts.registry import registry

from .p12_report import build, compare, summary, trail
from .suite import RUNS

ARMS = (RUNS / "p12/p12", RUNS / "p13/p13")
OUT = RUNS / "p13/report"


def validate_react(audit):
    counter = Counter()
    probes = Counter()
    versions = audit["prompts"]
    for role in PROBES:
        key = "role_" + role
        if versions.get(key) != registry.versions[key]:
            raise ValueError("缺少独立角色提示词版本")
    actions = {
        "inspect_product",
        "search_designs",
        "selling_copy",
        "compose_candidates",
        "evaluate_layout",
    }
    for e in audit["delegations"]:
        role = e["agent"]
        if bool(e["probe"]) != (e["tool"] in actions):
            raise ValueError("动作与观察记录不匹配")
        counter[role] += 1
        if e["policy"] != "local" or e["turn"] != counter[role]:
            raise ValueError("离线决策来源或角色工具顺序异常")
        if e["probe"]:
            if PROBES[role][0] != e["probe"]:
                raise ValueError("跨角色取证")
            probes[role] += 1
        if e["variant"] not in {"auto", "detailed"} or (
            e["variant"] == "detailed" and e["tool"] != "inspect_product"
        ):
            raise ValueError("固定检索深度下的离线参数异常")
    if set(probes) != set(PROBES):
        raise ValueError("角色观察记录不完整")
    return probes


def compare_react(pair):
    (old, _), (new, _) = pair
    trail(old)
    row = compare(pair)
    audit = new["execution"]
    probes = validate_react(audit)
    row["previous_events"] = [
        [e["agent"], e["tool"], e["shot"], e["status"], e["elapsed_ms"]]
        for e in old["execution"]["delegations"]
    ]
    row["before_steps"] = len(row["previous_events"])
    row["observations"] = sum(probes.values())
    row["detailed"] = any(e["variant"] == "detailed" for e in audit["delegations"])
    for item, e in zip(row["events"], audit["delegations"], strict=True):
        item.extend((e["probe"], e["variant"], e["turn"]))
    return row


def aggregate(pairs, rows):
    stats = summary(pairs, rows)
    stats["before_steps"] = sum(r["before_steps"] for r in rows)
    stats["observations"] = sum(r["observations"] for r in rows)
    stats["detailed"] = sum(r["detailed"] for r in rows)
    stats["observations_by_role"] = dict(Counter(e[0] for r in rows for e in r["events"] if e[5]))
    return stats


if __name__ == "__main__":
    build(arms=ARMS, out=OUT, compare_row=compare_react, summarize_group=aggregate)
