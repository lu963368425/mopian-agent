"""Role policy, capability, audit and recovery tests. No live models or application data."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.application.agents.specialists import Choice, Mission
from app.application.agents.supervisor import LIMITS, OWNER, load_limits
from app.application.harness import Harness, execution
from app.application.harness.budget import BudgetExceeded
from app.application.tools.product_tools import TOOLS
from app.domain.design.models import Kind, StudioError
from app.domain.execution import Limits, RunAudit
from app.infrastructure.config import ASSETS, Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.queue.checkpoints import Encoder, decode
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


def test_manifest_permissions_and_config(tmp_path):
    assert set(LIMITS) == {"product", "retrieval", "marketing", "visual", "quality"}
    assert set(TOOLS) - OWNER.keys() == {
        "create_product_set",
        "revise_product_set",
        "show_product_image",
    }
    path = tmp_path / "bad.toml"
    data = Path("configs/agents.toml").read_text()
    for altered in (
        data.replace("[product]", "[unknown]"),
        data.replace("[product]", "[product]\nimages = 1"),
        data.replace("[quality]", "[quality]\nallow = ['generate_plate']"),
    ):
        path.write_text(altered)
        with pytest.raises(ValueError):
            load_limits(path)


def test_contexts_only_receive_projected_fields_and_history(monkeypatch):
    run = Harness(None)
    team = run.supervisor
    agent = team.tools["product"].agent
    private = {"secret": "do not forward this"}
    seen = []

    def decide(mission):
        seen.append(mission)
        return Choice(mission.ready[0])

    monkeypatch.setattr(agent, "decide", decide)
    assert team.perform("inspect_product", lambda: private) is private
    other = team.tools["retrieval"].agent
    assert not other.history and len(agent.history) == 1
    assert "secret" not in run.audit().model_dump_json()
    assert seen == [Mission((("inspect_product", ""),))]
    assert team.propose((("verify_materials", ""), ("plan_campaign", "")), lead="scene", thin=True)
    assert seen[-1] == Mission((("verify_materials", ""),))
    assert not Harness(None).supervisor.tools["product"].agent.history
    with pytest.raises(StudioError):
        other.remember(agent.history[0])
    for _ in range(9):
        team.perform("compose_white", lambda: None)
    assert len(team.tools["visual"].agent.history) == 8
    assert len(run.audit().delegations) == 10


def test_reject_worker_tool_injection_and_unready_shot(monkeypatch):
    run = Harness(None)
    team = run.supervisor
    effects = []
    with pytest.raises(StudioError):
        team.perform("bogus", lambda: effects.append("bad"))
    with pytest.raises(StudioError):
        team.tools["marketing"].propose(Mission((("generate_plate", ""),)))
    with pytest.raises(StudioError):
        team.dispatch(
            ("repair_layout", "detail"),
            lambda: effects.append("bad"),
            ready=(("compose_white", "white"),),
        )
    with pytest.raises(StudioError):
        team.propose((("compose_candidates", "../bad"),))
    for task in (("generate_plate", ""), ("edit_campaign", "")):
        monkeypatch.setattr(team.tools["marketing"].agent, "decide", lambda m, t=task: Choice(t))
        with pytest.raises(StudioError):
            team.perform("selling_copy", lambda: effects.append("bad"))
    assert not effects and not team.events and not run.audit().agents["marketing"].steps


@pytest.mark.parametrize("attack", ["forged", "twice", "wrong", "nested"])
def test_sealed_capability_is_not_reusable(monkeypatch, attack):
    run = Harness(None)
    team = run.supervisor
    script, captures = [], []

    def execute(task, use):
        captures.append(use)
        if attack == "nested":
            return team.perform("generate_plate", lambda: script.append("bad"))
        if attack == "twice":
            use(task)
            return use(task)
        if attack == "wrong":
            return use(("generate_plate", ""))
        return None

    monkeypatch.setattr(team.tools["quality"].agent, "execute", execute)
    with pytest.raises(StudioError):
        team.perform("check_delivery", lambda: script.append("once"))
    with pytest.raises(StudioError):
        captures[0](("check_delivery", ""))
    assert script == (["once"] if attack == "twice" else [])
    assert team.events[-1].status == "failed"
    assert run.budget.actor == "supervisor"


def test_dynamic_planning_and_reviewer_feedback():
    team = Harness(None).supervisor
    candidates = (("compose_candidates", Kind.SCENE), ("compose_candidates", Kind.DETAIL))
    assert team.propose(candidates, lead=Kind.DETAIL).task == candidates[1]
    request = ("evaluate_layout", Kind.FEATURE)
    assert team.propose((*candidates, request)).task == request
    team.dispatch(request, lambda: "weak_type", feedback=lambda: True)
    assert team.events[-1].status == "repair"
    fix = ("repair_layout", Kind.FEATURE)
    assert team.propose((*candidates, fix), lead=Kind.SCENE, fixes=(Kind.FEATURE,)).task == fix
    assert not team.propose((("search_designs", ""),), thin=True).expand
    team.perform("search_subjects", lambda: {"候选图数": 0})
    assert team.events[-1].status == "empty"
    assert team.propose((("search_designs", ""),), thin=True).expand
    assert not team.propose((("search_designs", ""),), thin=False).expand


def test_checkpoint_and_global_budget_never_double_debit():
    cfg = Settings(limits=Limits(tokens=3000, requests=3))
    with execution(cfg) as run:
        meter = run.budget.agents["marketing"]
        meter.limits = meter.limits.model_copy(update={"requests": 1, "tokens": 500})

        def write():
            body = {"messages": []}
            with run.budget.reserve(body) as usage:
                assert body["max_tokens"] <= 500
                usage["total_tokens"] = 120

        run.supervisor.perform("selling_copy", write)
        state = decode(json.loads(json.dumps(Encoder().encode(run.snapshot()))), None)
    with execution(cfg) as restored:
        restored.restore(state)
        assert restored.supervisor.tools["marketing"].agent.history == tuple(run.supervisor.events)
        assert restored.audit().agents["marketing"].tokens == restored.audit().tokens == 120
        with pytest.raises(BudgetExceeded, match="marketing"):
            restored.supervisor.perform("selling_copy", lambda: reserve(restored, {"messages": []}))
        assert restored.audit().requests == 1
        restored.supervisor.perform("review_exports", lambda: reserve(restored, {"messages": []}))
        assert restored.audit().requests == 2
        # Restoring twice replaces the per-role histories instead of appending.
        restored.restore(state)
        assert len(restored.supervisor.events) == 1
        assert restored.audit().requests == 1
        for key in ("delegations", "agents"):
            state.pop(key)
        restored.restore(state)
        assert not restored.audit().delegations and restored.audit().requests == 1
    old = run.audit().model_dump(exclude={"agents", "delegations"})
    assert RunAudit.model_validate(old).agents == {}


def reserve(run, body):
    with run.budget.reserve(body):
        return True


def test_role_tokens_step_limit_images_and_errors():
    run = Harness(Settings(limits=Limits(requests=6, images=4)))
    with pytest.raises(BudgetExceeded, match="product"):
        run.supervisor.perform("inspect_product", lambda: reserve(run, {"prompt": "not allowed"}))
    with pytest.raises(BudgetExceeded, match="marketing"):
        run.supervisor.perform("selling_copy", lambda: reserve(run, {"messages": ["x" * 70000]}))
    assert run.budget.requests == 0
    visual = run.budget.agents["visual"]
    visual.limits = visual.limits.model_copy(update={"steps": 1})

    def timeout():
        with run.budget.reserve({"prompt": "test"}):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        run.supervisor.perform("generate_plate", timeout)
    assert visual.failures == visual.requests == visual.images == run.audit().images == 1
    with pytest.raises(BudgetExceeded, match="步数"):
        run.supervisor.perform("generate_plate", timeout)
    assert run.budget.actor == "supervisor"


@pytest.mark.parametrize(("maximum", "expected"), [(1, 1), (4, 2)])
def test_parallel_global_and_role_budget(maximum, expected):
    with execution(Settings(limits=Limits(images=maximum))) as run:

        def generate():
            try:
                return run.supervisor.perform(
                    "generate_plate", lambda: reserve(run, {"prompt": "test"})
                )
            except BudgetExceeded:
                return False

        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(copy_context().run, generate) for _ in range(6)]
            assert sum(j.result() for j in jobs) == expected
        assert run.audit().agents["visual"].images == run.audit().images == expected


def test_model_operation_is_scoped_before_transport():
    cfg = Settings()
    calls = []

    def reply(req):
        calls.append(req.url.host)
        return httpx.Response(200, json={"usage": {"total_tokens": 24}})

    provider = ModelProvider(cfg, httpx.MockTransport(reply))
    with execution(cfg) as run:

        def send(label):
            return provider.request("https://mock.invalid/test", "secret", {"messages": []}, label)

        with pytest.raises(StudioError, match="无权"):
            run.supervisor.perform("review_campaign", send, "卖点多角度创作")
        run.supervisor.perform("selling_copy", send, "卖点多角度创作")
        send("对话模型")
        audit = run.audit()
        assert len(calls) == audit.requests == 2
        assert [c.agent for c in audit.calls] == ["marketing", "supervisor"]
        assert audit.agents["marketing"].tokens == 24 and audit.tokens == 48
        assert audit.agents["quality"].requests == 0
        assert "secret" not in audit.model_dump_json()


def test_model_permissions_for_every_operation():
    from app.application.harness.meter import OPERATIONS

    expected = {
        "product": {"category", "concept", "particles"},
        "retrieval": {"category", "reference"},
        "marketing": {"copywriting", "copy_facts", "copy_angles", "copy_judge"},
        "visual": {"creative", "image", "edit"},
        "quality": {"screen", "review"},
    }
    assert set(OPERATIONS.values()) == {"chat", "agent_decision"}.union(*expected.values())
    for role, allowed in expected.items():
        for operation in [*OPERATIONS.values(), "unknown"]:
            run = Harness(None)
            with run.budget.delegate(role):
                if operation in allowed:
                    with run.supervisor.authorize(operation):
                        assert run.budget.actor == role
                else:
                    with (
                        pytest.raises(StudioError, match="无权"),
                        run.supervisor.authorize(operation),
                    ):
                        pytest.fail("模型权限检查未生效")
                    assert run.guards == ["agent_operation"]
            assert run.budget.actor == "supervisor"


def test_supervisor_read_only_fastapi_does_not_spawn_design(tmp_path):
    cfg = replace(
        Settings(), data=tmp_path, vector_search=False, semantic_search=False, shopping=False
    )
    with TestClient(create_app(cfg, vision=LocalVision(None))) as api:
        response = api.post(
            "/api/chat",
            data={"message": "只分析商品，不要制图", "search": "false"},
            files={"image": ("private.png", (ASSETS / "headphones.png").read_bytes(), "image/png")},
        )
        assert response.status_code == 200, response.text
        turn = response.json()["turns"][0]
        report = turn["run"]["execution"]
        assert not turn["job"] and report["requests"] == 0
        assert [d["agent"] for d in report["delegations"]] == ["product"]
        assert "private.png" not in str(report)
