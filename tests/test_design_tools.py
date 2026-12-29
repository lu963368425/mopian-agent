"""隔离的生成、评估和返工测试。所有网络请求均由本地替身接管。"""

from types import SimpleNamespace

import pytest
from PIL import Image

from app.application.agents.agent import DesignAgent
from app.application.design.creative import direct
from app.application.evaluation.set_review import review_set
from app.application.harness import execution
from app.application.product.product_source import bind_source
from app.application.tools.design_tools import DesignTools, inspect_plate
from app.domain.design.art import Production, SceneCheck, VisualVerdict
from app.domain.design.models import Brief, Kind, Profile, StudioError
from app.domain.execution import Limits
from app.domain.session.chat import Direction
from app.infrastructure.llm.art_provider import screen_scene
from app.infrastructure.rendering.compositor import PillowCompositor
from app.infrastructure.rendering.studio import photo_stage


def sample(folder):
    im = Image.new("RGBA", (180, 310), "#fd6027")
    im.save(folder / "cutout.png")
    profile = Profile(
        name="水杯",
        category="水杯",
        source="实拍",
        color="暖棕色",
        method="fixture",
        original_size=im.size,
    )
    p = DesignAgent(None, False).compose(Brief(name=profile.name), profile, None)
    bind_source(p, folder, im)
    direct(p, folder, None, "", lambda *_: None)
    p.production = Production(strategy="studio")
    return p, im


def plate(folder):
    plan, im = sample(folder)
    plan.brief.mode = "model"
    Image.new("RGB", (640, 640), "#eedcc5").save(folder / "background.png")
    plan.scene_checks[Kind.SCENE] = SceneCheck(
        accepted=True, observed="空景", mark_region="none", reasons=[]
    )
    return plan, im


class Fake:
    can_analyze_art = True

    def __init__(self, verdict="empty", reviews=()):
        self.verdict = verdict
        self.reviews = list(reviews)
        self.n = 0

    def screen_scene(self, bg):
        self.n += 1
        return self.verdict

    def review_set(self, *_):
        if not self.reviews:
            raise StudioError("服务不可用")
        return VisualVerdict(
            **({"scene": [], "white": [], "feature": [], "detail": []} | self.reviews.pop(0))
        )


def test_dynamic_order_and_loop_guard(tmp_path, monkeypatch):
    p, im = sample(tmp_path)
    tools = DesignTools(
        SimpleNamespace(agent=None, renderer=None),
        tmp_path,
        p,
        Direction(strategy="graphic"),
        None,
        im,
        "",
        {},
    )
    tools.done.update((name, "") for name in ["verify_source", "plan_campaign", "direct_shots"])
    assert tools.next_task() == ("compose_candidates", Kind.FEATURE)
    tools.done.add(tools.next_task())
    assert tools.next_task() == ("evaluate_layout", Kind.FEATURE)
    tools.done.add(tools.next_task())
    tools.pending[Kind.FEATURE] = "sparse"
    assert tools.next_task() == ("repair_layout", Kind.FEATURE)
    monkeypatch.setattr(tools, "next_task", lambda: ("verify_source", ""))
    with pytest.raises(StudioError, match="重复"):
        tools.run()


@pytest.mark.parametrize(
    "verdict,expected", [("empty", "photo"), ("uncertain", "light"), ("reject", "local")]
)
def test_verified_scene_and_file_binding(tmp_path, verdict, expected):
    plan, _ = plate(tmp_path)
    provider = Fake(verdict)
    inspect_plate(provider, tmp_path, plan)
    assert plan.production.background == expected
    assert plan.scene_checks[Kind.SCENE].accepted == (verdict != "reject")
    assert provider.n == 1
    if expected == "photo":
        frame = plan.creative.story.scene
        assert photo_stage(tmp_path, plan, frame).size == (1600, 1600)
        (tmp_path / "background.png").write_bytes(b"changed")
        with pytest.raises(StudioError, match="不一致"):
            photo_stage(tmp_path, plan, frame)


def test_no_optional_check_when_budget_reserved_or_ocr_absent(tmp_path):
    p, _ = plate(tmp_path)
    provider = Fake()
    with execution(SimpleNamespace(limits=Limits(requests=1))):
        assert "额度" in inspect_plate(provider, tmp_path, p)
    p.scene_checks[Kind.SCENE].mark_region = "unchecked"
    assert "仅提取光色" in inspect_plate(provider, tmp_path, p)
    assert provider.n == 0 and not p.production.verified_sha256


@pytest.mark.parametrize("reply", ['{"scene":"yes"}', '{"scene":"empty","file":"temp"}', "bad"])
def test_rejects_untrusted_approval(reply):
    cfg = SimpleNamespace(reference_model="glm-test", reference_key="", reference_url="")
    provider = SimpleNamespace(
        cfg=cfg, request=lambda *_: {"choices": [{"message": {"content": reply}}]}
    )
    assert screen_scene(provider, Image.new("RGB", (5, 5))) == "uncertain"


def test_distinct_candidates_locked_on_rewrite(tmp_path):
    p, _ = sample(tmp_path)
    renderer = PillowCompositor()
    shot = p.shots[0]
    renderer.render(tmp_path, p, shot)
    rows = p.production.candidates["scene"]
    assert len({row.title for row in rows}) == 3
    assert len({row.frame.model_dump_json() for row in rows}) == 3
    assert [row.score for row in rows] == sorted((r.score for r in rows), reverse=True)
    assert all(
        0 <= r.score <= 100 and "quiet" in r.metrics and "hierarchy" in r.metrics for r in rows
    )
    old = p.checks[shot.kind].bounds
    shot.text.headline = "温暖好时光"
    renderer.render(tmp_path, p, shot)
    assert p.checks[shot.kind].bounds == old
    assert p.checks[shot.kind].source_match


def test_missing_review_discards_photographic_candidates(tmp_path):
    plan, im = plate(tmp_path)
    provider = Fake()
    inspect_plate(provider, tmp_path, plan)
    renderer = PillowCompositor()
    renderer.render(tmp_path, plan, plan.shots[0])
    assert any(r.photo for r in plan.production.candidates["scene"])
    review_set(provider, renderer, plan, im, tmp_path, lambda *_: None)
    assert plan.review.status == "manual" and plan.review.changes
    assert plan.production.background == "light"
    assert not any(r.photo for r in plan.production.candidates["scene"])


@pytest.mark.parametrize("repeated", [True, False])
def test_visual_issues_reflow_one_role_once(tmp_path, repeated):
    plan, im = plate(tmp_path)
    issue = {"detail": ["weak_type"]}
    provider = Fake(reviews=[issue, issue if repeated else {}])
    calls = []
    renderer = SimpleNamespace(render=lambda folder, p, shot: calls.append(shot.kind))
    review_set(provider, renderer, plan, im, tmp_path, lambda *_: None)
    assert calls == [Kind.DETAIL] and plan.production.repairs == {"detail": "weak_type"}
    assert len(plan.review.rounds) == 2
    assert plan.review.status == ("manual" if repeated else "passed")


def test_table_alignment_keeps_the_product_on_the_visible_surface():
    from app.infrastructure.rendering.studio import align_table

    wall = Image.new("RGB", (400, 400), "#ac9578")
    assert align_table(wall, "right") is wall
    wall.paste("#f3ece3", (0, 300, 400, 338))
    wall.paste("#42352b", (0, 338, 400, 400))
    fixed = align_table(wall, "right")
    assert fixed.size == wall.size and fixed.getpixel((286, 367)) == (243, 236, 227)


@pytest.mark.parametrize(
    ("requests", "code", "count"), [(3, "1302", 2), (2, "1302", 1), (3, "1111", 1)]
)
def test_only_retry_explicit_flash_congestion_with_spare_budget(monkeypatch, requests, code, count):
    from app.domain.design.models import ModelHTTPError
    from app.infrastructure.llm.provider import ModelProvider

    cfg = SimpleNamespace(
        reference_model="glm-4.6v-flash",
        reference_key="fixture",
        reference_url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
        limits=Limits(requests=requests),
    )
    provider = ModelProvider(cfg)

    def busy(*_):
        raise ModelHTTPError("busy", 429, code)

    monkeypatch.setattr(provider, "_send", busy)
    monkeypatch.setattr("app.infrastructure.llm.art_provider.time.sleep", lambda _: None)
    with execution(cfg) as run:
        with pytest.raises(ModelHTTPError):
            screen_scene(provider, Image.new("RGB", (9, 9)))
        assert run.audit().requests == count and not run.audit().images
