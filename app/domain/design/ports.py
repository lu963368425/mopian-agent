from pathlib import Path
from typing import Protocol

from PIL import Image

from app.domain.catalog.discovery import SearchTerms
from app.domain.design.art import LayoutAdvice, Storyboard, VisualVerdict
from app.domain.design.models import Brief, Concept, DesignPlan, Profile, Shot, Style


class ProductVision(Protocol):
    def analyze(self, path: Path, image: Image.Image, name: str) -> tuple[Profile, Image.Image]: ...


class CreativeProvider(Protocol):
    @property
    def can_analyze_art(self) -> bool: ...
    @property
    def can_edit_scene(self) -> bool: ...
    @property
    def can_edit_subject(self) -> bool: ...
    @property
    def can_edit_feature(self) -> bool: ...
    def discover_terms(self, subject: Image.Image) -> SearchTerms | None: ...
    def screen_scene(self, background: Image.Image) -> str: ...
    def review_set(
        self, original: Image.Image, folder: Path, shots: list[Shot]
    ) -> VisualVerdict: ...
    def plan_story(self, subject: Image.Image, *, context: str = "") -> Storyboard: ...
    def analyze_art(
        self,
        subject: Image.Image,
        folder: Path,
        count: int,
        *,
        context="",
        eligible=(),
        attempts=None,
        progress=None,
    ) -> LayoutAdvice: ...
    def edit_scene(
        self, folder: Path, advice: LayoutAdvice | None, prompt: str, secondary: int | None = None
    ) -> Image.Image: ...

    @property
    def can_plan_ads(self) -> bool: ...
    def observe_ads(self, subject: Image.Image, facts: dict) -> dict: ...
    def write_angles(self, data: dict) -> list[dict[str, str]]: ...
    def blind_review(self, ballot: dict) -> dict: ...
    def write_ads(self, subject: Image.Image, context: dict) -> list[dict[str, str]]: ...
    def concept(self, image: Image.Image, brief: Brief) -> Concept: ...
    def generate_scene(
        self,
        style: Style,
        category: str,
        scene_prompt: str = "",
        composition: str = "",
        *,
        stage: str = "",
    ) -> Image.Image: ...


class Compositor(Protocol):
    def render(self, folder: Path, plan: DesignPlan, shot: Shot) -> None: ...


class Jobs(Protocol):
    def publish_edit(
        self, job_id: str, folder: Path, plan: DesignPlan, version: int | None
    ) -> None: ...

    def update(
        self, job_id: str, state: str, progress: int, message: str, plan: DesignPlan | None = None
    ) -> None: ...
