"""Reproduce policy decisions in the current code and the archived P0 implementation.

Only the provider reply, render candidates and scoring observations are simulated.
No live conversation, hosted model or customer storage is involved.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Row

import numpy as np
from PIL import Image


def route(**changes):
    from app.application.agents.orchestrator import Orchestrator
    from app.application.harness import Harness
    from app.application.tools.product_tools import ProductTools, VectorInput
    from app.application.workflows.turn import ProductTurn
    from app.domain.session.chat import Direction

    turn = ProductTurn.__new__(ProductTurn)
    turn.__dict__.update(
        image=True,
        profile=Row(warnings=[]),
        text="帮我制作一套商品图",
        product="",
        read_only=False,
        guided_search=True,
        vector_pending=[],
        observations=[{"tool": "search_subjects"}],
        cfg=Row(chat_model="fixture", native_tools=True),
        final=None,
        hybrid=True,
        search_terms=None,
        semantic_query=Row(category="耳机"),
        require_search=False,
        sources=[],
        hits=[],
        batch=None,
        history=[],
        job_id="",
        collect_requested=False,
        study=Row(status="ready"),
        mode="model",
        blocked_sources=False,
        hint=Direction(action="create"),
        provider=Row(choose_tool=lambda *_: Direction(answer="已为你生成四张图。")),
    )
    turn.__dict__.update(changes)
    tools = ProductTools.__new__(ProductTools)
    tools.turn, tools.harness, tools.failed = turn, Harness(turn.cfg), None
    # Reproduce a real completed retrieval in both the supervisor and private worker context.
    # The frozen P0 Harness only has the public turn observation.
    if hasattr(tools.harness, "supervisor") and any(
        item["tool"] == "search_subjects" for item in turn.observations
    ):
        tools.harness.supervisor.perform("search_subjects", lambda: {"候选图数": len(turn.hits)})
    result = Orchestrator(turn, tools).choose([], 3)
    if isinstance(result, Direction):
        return "纯文字回复"
    name, params = result
    if name == "search_designs":
        return f"设计库取 {VectorInput.model_validate(params).top_k} 张"
    if name == "create_product_set":
        return "本地合成" if turn.mode == "local" else "请求制图"
    return {"analyze_references": "分析本地候选", "search_products": "补充授权来源"}[name]


def quota():
    from app.application.harness import Harness, active
    from app.application.tools.design_tools import DesignTools
    from app.domain.execution import Limits

    calls = []
    tools = Row(
        step=lambda *_: None,
        agent=Row(prepare_scene=lambda *_: calls.append(1)),
        prod=Row(),
        plan=Row(background="", profile=Row(warnings=[])),
        folder=None,
        scene_prompt="",
    )
    token = active.set(Harness(Row(limits=Limits(images=0))))
    try:
        DesignTools.background(tools, None)
        # P0 still checks the budget downstream. This distinguishes the planning boundary only.
        return "进入背景工具" if calls else "直接本地布景"
    finally:
        active.reset(token)


class Plan(Row):
    def model_copy(self, deep):
        return deepcopy(self)


def reflow(mode):
    from app.application.evaluation.campaign import review_campaign
    from app.domain.design.models import Kind

    k = Kind.DETAIL
    options = [
        Row(
            title=str(i),
            frame=True,
            score=90 - i,
            ad_score=4.6 - i / 10,
            photo=False,
            metrics={},
            anchor="left",
        )
        for i in range(4)
    ]
    plan = Plan(
        production=Row(candidates={k: options}, unified=False, repairs={}),
        creative=Row(options={k: options}),
        shots=[Row(kind=k, label="细节图")],
        checks={
            k: Row(
                source_match=True,
                contrast=7,
                take_ids=[0],
                crop=False,
                particles=0,
                long_edge=0.9,
                attempts=1,
            )
        },
    )
    attempts = []

    def campaign(images, prompts):
        n = len(images)
        return (
            np.tile([1.0, 0.0], (n, 1)),
            np.full(n, 3.0 if n == 4 else 4.4),
            np.zeros((n, len(prompts))),
        )

    def render(folder, test, shot, *, destination):
        index = int(test.creative.options[k][0].title)
        attempts.append(index)
        if mode == "unsafe" or (mode == "retry" and index == 1):
            test.checks[k].source_match = False
        for suffix in ("", "-small"):
            Image.new("RGB", (96, 96), "blue").save(destination / f"detail{suffix}.jpg")

    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for role in Kind:
            Image.new("RGB", (96, 96), "red").save(folder / f"{role}.jpg")
        original = (folder / "detail.jpg").read_bytes()
        review_campaign(
            Row(render=render, judge=Row(campaign=campaign)), plan, None, folder, lambda *_: None
        )
        changed = original != (folder / "detail.jpg").read_bytes()
        if len(attempts) > 2 or len(set(attempts)) != len(attempts):
            raise RuntimeError("重排次数异常")
        if changed != (plan.commercial_review.status == "replaced"):
            raise RuntimeError("交付文件与决策不符")
        return f"采用备选 {attempts[-1]}" if changed else "保留原图"


def cases():
    hits = [
        Row(asset=Row(demo=False, category="耳机", space="subject", product_id=i)) for i in range(2)
    ]
    return [
        ["主体召回为空，设计库未查", route(vector_pending=["search_designs"]), "设计库取 6 张"],
        [
            "已有两个不同的同类主体",
            route(vector_pending=["search_designs"], hits=hits),
            "设计库取 4 张",
        ],
        ["只允许本地且已有参考", route(hits=hits), "分析本地候选"],
        ["已获准补搜，且本地无参考", route(sources=["brand"]), "补充授权来源"],
        ["明确要求出图，模型却提前报完工", route(), "本地合成"],
        ["只问能否制图，禁止自动提交", route(text="能否生成？"), "纯文字回复"],
        ["仅分析，不允许生成", route(read_only=True), "纯文字回复"],
        ["已交付，禁止重复提交", route(job_id="completed"), "纯文字回复"],
        ["生图预算为零，提前改用本地", quota(), "直接本地布景"],
        ["首选未通过主体校验，次选可用", reflow("retry"), "采用备选 2"],
        ["备选均未通过主体校验", reflow("unsafe"), "保留原图"],
        ["首选已通过，无需继续试排", reflow("ok"), "采用备选 1"],
    ]


def compare():
    tag = "mopian-p0-interview"
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG"}}
    env.update(PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1")

    def evaluate(folder):
        out = subprocess.check_output(
            [sys.executable, "-B", "-m", "eval.plan_probe", "--one"], cwd=folder, env=env, text=True
        )
        return json.loads(out.splitlines()[-1])

    with TemporaryDirectory() as tmp:
        old = Path(tmp)
        raw = subprocess.check_output(["git", "archive", tag, "app", "configs"], cwd=root)
        with tarfile.open(fileobj=BytesIO(raw)) as archive:
            archive.extractall(tmp, filter="data")
        (old / "eval").mkdir()
        (old / "eval/__init__.py").touch()
        (old / "eval/plan_probe.py").write_bytes(Path(__file__).read_bytes())
        before = evaluate(old)
    after = evaluate(root)
    rows = []
    for (name, a, target), (label, b, goal) in zip(before, after, strict=True):
        if name != label or target != goal or b != goal:
            raise RuntimeError((label, b, goal))
        rows.append({"name": name, "before": a, "after": b, "target": goal})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()
    if args.one:
        print(json.dumps(cases(), ensure_ascii=False))
    else:
        path = Path(__file__).with_name("runs") / "plan-probe.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(compare(), ensure_ascii=False, indent=2))
        print(path)
