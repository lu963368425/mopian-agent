"""无需商品图库，验证五角色离线评测的回执与返工约束。"""

import pytest

from app.application.harness import Harness
from eval.p12_report import trail


def sample():
    run = Harness(None)
    tools = ["inspect_product", "search_subjects", "search_designs", "analyze_references"]
    run.tools = [*tools, "create_product_set"]

    def step(name, shot="", repair=False):
        run.supervisor.dispatch(
            (name, shot), lambda: {"候选图数": 5, "入选图数": 6}, feedback=lambda: repair
        )

    for tool in [
        *tools,
        "draft_copy",
        "verify_source",
        "plan_campaign",
        "edit_campaign",
        "selling_copy",
        "direct_shots",
    ]:
        step(tool)
    step("compose_white", "white")
    for shot in ("scene", "feature", "detail"):
        step("compose_candidates", shot)
        step("evaluate_layout", shot, shot == "scene")
        if shot == "scene":
            step("repair_layout", shot)
    step("review_campaign")
    step("check_delivery")
    return {"case": {"id": "test"}, "execution": run.audit().model_dump(mode="json")}


def test_one_repair_with_real_receipts():
    assert trail(sample()) == ["scene"]


@pytest.mark.parametrize("issue", ["role", "meter", "early", "unjustified", "after_review", "call"])
def test_reject_invalid_team_records(issue):
    row = sample()
    audit = row["execution"]
    events = audit["delegations"]
    if issue == "role":
        events[0]["agent"] = "visual"
    elif issue == "meter":
        audit["agents"]["marketing"]["steps"] += 1
    elif issue == "early":
        events[11], events[12] = events[12], events[11]
    elif issue == "unjustified":
        events[12]["status"] = "done"
    elif issue == "after_review":
        events[-2], events[-3] = events[-3], events[-2]
    else:
        audit["requests"] = 1
    with pytest.raises(ValueError):
        trail(row)
