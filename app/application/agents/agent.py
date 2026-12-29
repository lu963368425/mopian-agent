"""套图设计服务。根据后端路由选择文案和空景，分层渲染由工作流负责。"""

import re
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from app.application.design.copywriting import UNVERIFIED, label_cues, redundant
from app.application.design.marketing import FILLER, NO_IMAGE, RISK, plan_copy
from app.application.harness import recovery
from app.application.retrieval.design_rag import Knowledge, knowledge
from app.domain.design.art import SceneCheck
from app.domain.design.models import (
    Brief,
    Concept,
    DesignPlan,
    Kind,
    Profile,
    Shot,
    StudioError,
    Style,
)
from app.domain.design.ports import CreativeProvider

SCENE_NAMES = {Style.GARDEN: "自然光影", Style.WARM: "暖调影棚", Style.COOL: "清透冷调"}


def ground_direction(direction, hint, profile):
    """营销属性不能由整图颜色、竞品图或生成模型自行补充。"""
    for field in ("name", "headline", "subtitle", "selling_points"):
        value = getattr(direction, field)
        supplied = getattr(hint, field)
        if not value or value == supplied:
            continue
        if (
            field == "selling_points"
            or UNVERIFIED.search(value)
            or (
                field in ("headline", "subtitle")
                and (
                    redundant(value, profile)
                    or RISK.search(value)
                    or FILLER.search(value)
                    or NO_IMAGE.search(value)
                    or (profile.source == "通用文案" and re.search(r"补电|充电|插座", value))
                )
            )
        ):
            setattr(direction, field, supplied)
        elif field == "name" and profile.category != "未确认" and value != profile.category:
            direction.name = hint.name or profile.category


class DesignAgent:
    def __init__(
        self,
        provider: CreativeProvider | None,
        use_vision: bool,
        package_reader=None,
        food_check=None,
        segmenter=None,
        *,
        design_library: Callable[[], Knowledge] = knowledge,
        appearance_encoder=None,
    ):
        self.appearance_encoder = appearance_encoder
        self.design_library = design_library
        self.segmenter = segmenter
        self.food_check = food_check
        self.package_reader = package_reader
        self.provider = provider
        self.use_vision = use_vision

    def plan(
        self, brief: Brief, profile: Profile, image: Image.Image, *, subject=None
    ) -> DesignPlan:
        return self.compose(brief, profile, self.recognize(brief, profile, image), subject=subject)

    def recognize(self, brief: Brief, profile: Profile, image: Image.Image) -> Concept | None:
        idea: Concept | None = None
        if brief.mode == "model" and self.use_vision and self.provider:
            from app.application.harness.budget import BudgetExceeded

            try:
                idea = self.provider.concept(image, brief)
            except BudgetExceeded as exc:
                profile.warnings.append(str(exc))
        if idea:
            # 避免把模型产生的数字规格、认证或夸大承诺印到成图。参数原文走用户卖点字段。
            for field in ("headline", "detail", "category"):
                if re.search(r"\d|认证|第一|最强|百分百|绝对|永久|顶级", getattr(idea, field)):
                    raise StudioError(
                        "图文模型返回了未经确认的规格或承诺，请改用本地合成并填写真实卖点。"
                    )
            profile.category = idea.category
            if not brief.name:
                profile.name = idea.category
                profile.source = "图文模型"
                profile.warnings = [w for w in profile.warnings if not w.startswith("未识别")]
            profile.warnings.append("文案由模型辅助撰写，请核对图片中的名称与卖点。")
        if self.package_reader and not brief.name and not idea:
            from app.application.design.art import recognize_packaging

            recognize_packaging(profile, image, self.package_reader)
        elif self.package_reader and not brief.selling_points:
            # 用户指定名称或视觉模型已识别品类时，只提取本品短语，不改名、不复用竞品信息。
            profile._copy_cues = label_cues(self.package_reader(image) or "")
        return idea

    def compose(
        self,
        brief: Brief,
        profile: Profile,
        idea: Concept | None,
        *,
        subject=None,
        proposals=None,
        request="",
    ) -> DesignPlan:
        from app.application.design.appearance import observe
        from app.application.design.copywriting import category

        encoder = (
            self.appearance_encoder()
            if self.appearance_encoder is not None and subject is not None
            else None
        )
        visual = observe(encoder, subject, category(profile))
        cfg = getattr(self.provider, "cfg", None)
        writer = None
        if (
            brief.mode == "model"
            and getattr(cfg, "copy_vision", False)
            and not getattr(cfg, "copy_p8", False)
            and cfg.reference_model
            and cfg.reference_url
        ):
            writer = getattr(self.provider, "write_ads", None)
        selection = plan_copy(
            brief,
            profile,
            idea,
            subject,
            proposals,
            request=request,
            observation=visual,
            writer=writer,
        )
        copy = selection.winner.copy
        shots = [
            Shot(kind=Kind.SCENE, label="场景海报", text=copy[Kind.SCENE]),
            Shot(kind=Kind.WHITE, label="白底主图"),
            Shot(kind=Kind.FEATURE, label="卖点展示", text=copy[Kind.FEATURE]),
            Shot(kind=Kind.DETAIL, label="细节特写", text=copy[Kind.DETAIL]),
        ]
        return DesignPlan(
            layout_version=2,
            marketing=selection.summary,
            brief=brief,
            profile=profile,
            shots=shots,
            background="模型生成"
            if brief.mode == "model"
            else SCENE_NAMES[brief.style] + " · 本地",
        )

    def prepare_scene(self, folder: Path, plan: DesignPlan, scene_prompt: str = ""):
        plan.scene_checks.clear()
        if plan.brief.mode == "model":
            assert self.provider is not None
            category = plan.profile.category
            if category == "未确认":
                category = (plan.references.category if plan.references else "") or "product"
            art = plan.references.art if plan.references else None
            from app.application.design.art import stage_prompt
            from app.application.evaluation.scene_quality import is_food

            food = is_food(plan, scene_prompt)
            prompt = stage_prompt(plan, scene_prompt)
            secondary = None
            if art:
                secondary = next(
                    (
                        i
                        for i, s in enumerate(plan.references.samples[:6], 1)
                        if i != art.advice.reference
                        and s.library != "subject"
                        and s.tone != "明亮白底"
                    ),
                    None,
                )
            if getattr(self.provider, "can_edit_scene", False) and (
                art or getattr(self.provider, "can_edit_subject", False)
            ):
                try:
                    scene = self.provider.edit_scene(
                        folder, art.advice if art else None, prompt, secondary
                    )
                    plan.background = (
                        "多图参考生成 · 原主体合成" if art else "底图参考生成 · 原主体合成"
                    )
                except (OSError, StudioError):
                    recovery("edit_fallback")
                    plan.background = SCENE_NAMES[plan.brief.style] + " · 本地"
                    plan.profile.warnings.append("参考生图不可用，已改用本地背景，未重复提交生图。")
                    return
            else:
                from app.application.harness.budget import BudgetExceeded

                try:
                    scene = self.provider.generate_scene(plan.brief.style, category, stage=prompt)
                except StudioError as exc:
                    if not food and not isinstance(exc, BudgetExceeded):
                        raise
                    # 服务失败时原商品仍可安全合成，不重复提交。
                    recovery("image_fallback")
                    reason = f"空景不可用，{exc}"
                    plan.scene_checks[Kind.SCENE] = SceneCheck(accepted=False, reasons=[reason])
                    plan.background = SCENE_NAMES[plan.brief.style] + " · 本地"
                    plan.profile.warnings.append(f"{reason} 已改用本地光色，未重试生图。")
                    return
            if not self.accept_background(scene, plan):
                plan.background = SCENE_NAMES[plan.brief.style] + " · 本地"
                return
            scene.save(folder / "background.png")
            if food or plan.source:
                plan.background = "模型空景光色 · 原图实物合成"
            if not food and art and getattr(self.provider, "can_edit_feature", False):
                reverse = {"left": "right", "right": "left", "center": "center"}[art.advice.anchor]
                request = f"风格{plan.brief.style.value}。柔和侧光，空墙和空台面。Keep {reverse} and top empty."
                try:
                    feature = self.provider.edit_scene(folder, art.advice, request, secondary)
                    if self.accept_background(feature, plan, Kind.FEATURE):
                        feature.save(folder / "feature-background.png")
                except (StudioError, OSError):
                    plan.profile.warnings.append("卖点场景不可用，改用原图局部放大。")

    def accept_background(self, scene, plan, kind=Kind.SCENE):
        """保留判断依据，不重新提交生图，也不把有问题的底片交给合成器。"""
        from app.application.evaluation.scene_quality import inspect_scene

        report = inspect_scene(scene, plan, self.package_reader, self.food_check)
        plan.scene_checks[kind] = report
        if not report.accepted:
            recovery("plate_rejected")
            reason = "、".join(report.reasons)
            alternate = "本地背景" if kind == Kind.SCENE else "原图局部放大"
            plan.profile.warnings.append(f"{reason}，已改用{alternate}。")
        return report.accepted
