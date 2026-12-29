"""Five bounded, synchronous agents. Policies see typed goals and their own receipts only."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from app.domain.design.models import StudioError
from app.domain.execution import Delegation

from .react import RoleAgent

Task = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Mission:
    ready: tuple[Task, ...]
    # Only projected, server-computed signals cross the role boundary.
    lead: str = ""
    fixes: tuple[str, ...] = ()
    thin_subjects: bool = False


@dataclass(frozen=True, slots=True)
class Choice:
    task: Task
    expand: bool = False


class Specialist(RoleAgent):
    role: ClassVar[str]
    label: ClassVar[str]
    tools: ClassVar[tuple[str, ...]]
    operations: ClassVar[frozenset[str]]

    history: tuple[Delegation, ...]

    def execute(self, task: Task, use: Callable[[Task], Delegation]) -> Delegation:
        """Receive one revocable tool, never a reference to the host registry."""
        if task[0] not in self.tools:
            raise StudioError("当前角色没有此工具的权限。")
        receipt = use(task)
        self.remember(receipt)
        return receipt

    def remember(self, receipt: Delegation):
        if receipt.agent != self.role or receipt.tool not in self.tools:
            raise StudioError("角色回执不匹配。")
        self.history = (*self.history[-7:], receipt)

    def decide(self, goal: Mission) -> Choice:
        raise NotImplementedError

    def first(self, goal: Mission):
        return min(goal.ready, key=lambda task: self.tools.index(task[0]))


class ProductAnalyst(Specialist):
    role, label = "product", "商品分析"
    tools = ("inspect_product", "verify_source", "verify_materials", "verify_revision")
    operations = frozenset({"category", "concept", "particles"})

    def decide(self, goal):
        # Additional views must not be accepted before a source has been verified.
        return Choice(self.first(goal))


class CompetitorResearcher(Specialist):
    role, label = "retrieval", "竞品检索"
    tools = (
        "search_subjects",
        "search_designs",
        "search_products",
        "analyze_references",
        "lookup_catalog",
        "study_layout",
    )
    operations = frozenset({"category", "reference"})

    def decide(self, goal):
        task = self.first(goal)
        searched = any(r.tool == "search_subjects" for r in self.history)
        return Choice(task, task[0] == "search_designs" and searched and goal.thin_subjects)


class MarketingWriter(Specialist):
    role, label = "marketing", "营销文案"
    tools = ("draft_copy", "plan_campaign", "edit_campaign", "selling_copy", "revise_copy")
    operations = frozenset({"copywriting", "copy_facts", "copy_angles", "copy_judge"})

    def decide(self, goal):
        return Choice(self.first(goal))


class VisualDesigner(Specialist):
    role, label = "visual", "视觉设计"
    tools = (
        "direct_shots",
        "generate_plate",
        "repair_layout",
        "compose_candidates",
        "compose_white",
        "render_revision",
    )
    operations = frozenset({"creative", "image", "edit"})

    def decide(self, goal):
        # Corrections preempt new compositions. Keep stable shot order after the hero.
        for task in goal.ready:
            if task[0] == "repair_layout" and task[1] in goal.fixes:
                return Choice(task)
        return Choice(next((t for t in goal.ready if t[1] == goal.lead), goal.ready[0]))


class QualityReviewer(Specialist):
    role, label = "quality", "质量评审"
    tools = (
        "screen_plate",
        "evaluate_layout",
        "review_campaign",
        "review_exports",
        "check_delivery",
    )
    operations = frozenset({"screen", "review"})

    def decide(self, goal):
        return Choice(self.first(goal))


TEAM = (ProductAnalyst, CompetitorResearcher, MarketingWriter, VisualDesigner, QualityReviewer)
