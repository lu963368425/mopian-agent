"""问卷校验不需要商品图片或真实人票。"""

from copy import deepcopy

import pytest

from eval.purchase_report import adoption, score_rows, survey, tally


def test_model_adoption_requires_returned_copy_and_completed_judgment():
    failed = {"model": False, "returned": False, "reviewed": True}
    rejected = {"model": False, "returned": True, "reviewed": True}
    selected = {"model": True, "returned": True, "reviewed": True}
    assert adoption([failed] * 3)["rate"] is None
    assert adoption([rejected] * 3)["rate"] == 0
    result = adoption([failed, rejected, selected, dict(selected, reviewed=False)])
    assert result["eligible"] == 2 and result["rate"] == 0.5
    assert result["returned"] == 3 and result["reviewed"] == 3


def test_same_panel_scores_do_not_include_local_bonus():
    marks = {"辨识度": 4, "购买理由": 9, "自然度": 2, "场景与选择": 6}
    candidate = {"voice": "消费场景", "text": {"headline": "示例"}, "scores": marks}
    row = {"panel": "独立模型评审完成", "candidates": [candidate]}
    assert score_rows(row)[0]["grades"] == [2, 3, 1]
    assert score_rows(row)[0]["total"] == 21
    assert score_rows(dict(row, panel="沿用规则评审")) == []
    marks["购买理由"] = 8
    with pytest.raises(ValueError, match="分值超界"):
        score_rows(row)


def batch_data():
    def side(value):
        return {
            "frames": {"feature": {"text": value, "hash": value * 64}, "white": {"hash": "f" * 64}}
        }

    data = {
        "base": "p6",
        "run": "p7",
        "rows": [
            {"id": "A", "old": side("a"), "new": side("b")},
            {"id": "B", "old": side("x"), "new": side("x")},
        ],
    }
    batch, pairs = survey(data)
    return data, {
        "session": "e" * 32,
        "batch": batch,
        "items": [
            {
                "id": "A",
                "order": pairs["A"][::-1],
                "answers": {"buy": "A", "proof": "tie", "voice": "neither"},
            }
        ],
    }


def test_order_and_denominator():
    data, vote = batch_data()
    assert tally(data, [])["responses"] == 0
    other = deepcopy(vote)
    other["session"] = "d" * 32
    other["items"][0]["order"].reverse()
    result = tally(data, [vote, other])
    assert result["axes"] == {
        "buy": {"old": 1, "new": 1},
        "proof": {"tie": 2},
        "voice": {"neither": 2},
    }
    assert result["pairs"] == 1 and result["responses"] == 2


@pytest.mark.parametrize(
    "fault",
    [
        "session",
        "duplicate",
        "unchanged",
        "unknown",
        "side",
        "wrong_batch",
        "incomplete",
        "wrong_image",
        "wrong_neutral",
        "empty",
    ],
)
def test_bad_ballot(fault):
    data, vote = batch_data()
    row = vote["items"][0]
    ballots = [vote]
    if fault == "session":
        ballots.append(deepcopy(vote))
    if fault == "duplicate":
        vote["items"].append(deepcopy(row))
    if fault == "unchanged":
        row["id"] = "B"
    if fault == "unknown":
        row["id"] = "invalid"
    if fault == "side":
        row["answers"]["buy"] = "new"
    if fault == "wrong_batch":
        vote["batch"] = "invalid"
    if fault == "incomplete":
        del row["answers"]["voice"]
    if fault == "wrong_image":
        row["order"][1] = "c" * 64
    if fault == "wrong_neutral":
        data["rows"][0]["new"]["frames"]["white"]["hash"] = "0" * 64
    if fault == "empty":
        vote["items"] = []
    with pytest.raises(ValueError):
        tally(data, ballots)
