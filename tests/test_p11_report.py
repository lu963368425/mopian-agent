"""整套选图记录与交付物的配对校验。无需本地评测图库。"""

from copy import deepcopy

import pytest

from eval.p11_report import ROLES, action, validate


def panel():
    layouts = ["窗光", "色面光影", "局部"]
    a = {"name": "AAA", "score": 70, "layouts": ["窗光", "柔光", "局部"], "reasons": []}
    b = {"name": "ABA", "score": 70.26, "layouts": layouts, "reasons": []}
    return {"options": [a, b], "selection": "ABA", "revised": False}, dict(
        zip(ROLES, layouts, strict=True)
    )


def test_delivered_layout_must_match_selected_version():
    review, layouts = panel()
    validate(review, layouts)
    layouts["feature"] = "手动排版"
    with pytest.raises(ValueError, match="入选布局"):
        validate(review, layouts)
    review["revised"] = True
    validate(review, layouts)


@pytest.mark.parametrize("issue", ["blocked", "threshold", "duplicate", "wrong"])
def test_detect_invalid_selection(issue):
    review, layouts = panel()
    options = review["options"]
    if issue == "blocked":
        options[1]["reasons"].append("实物偏差")
    elif issue == "threshold":
        options[1]["score"] = 70.25
    elif issue == "duplicate":
        options.append(deepcopy(options[1]))
    else:
        review["selection"] = "AAA"
    with pytest.raises(ValueError):
        validate(review, layouts)


def test_choose_action_is_only_a_lexical_check_on_feature():
    phrase = {"headline": "试色", "subtitle": "沿着色块挑深浅"}
    assert action({"copy": {"feature": phrase}})
    assert not action({"copy": {"scene": phrase, "feature": None}})
    assert not action({"copy": {"feature": {"headline": "天然美感", "subtitle": ""}}})
