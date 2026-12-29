"""实物合成回归，不访问云服务。"""

import pytest
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.design.art import stage_prompt
from app.application.evaluation.scene_quality import inspect_scene
from app.application.product.product_source import bind_source, digest
from app.application.workflows.workflow import GenerateSet
from app.domain.design.art import SceneCheck
from app.domain.design.models import Brief, Kind, StudioError, Style
from app.domain.session.chat import Direction
from app.infrastructure.rendering.compositor import PillowCompositor
from app.infrastructure.rendering.layout import compose
from app.infrastructure.vision.local import LocalVision


class Positive:
    def matches_particle(self, tile, expected):
        assert expected == "彩色裹衣花生"
        assert tile.size == (60, 60)
        return True


def setup(folder, detached=False):
    im = Image.new("RGBA", (760, 810))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((280, 50, 680, 750), 22, fill="#e3a141")
    draw.ellipse((300, 360, 354, 414), fill="#884a22")
    if detached:
        draw.ellipse((100, 610, 159, 669), fill="#67a744")
    profile, cut = LocalVision(None).analyze(folder / "input.png", im, "多彩花生")
    cut.save(folder / "cutout.png")
    plan = DesignAgent(None, False).compose(Brief(style=Style.WARM, mode="model"), profile, None)
    plan.profile.category = "小零食"
    return plan, im, cut


@pytest.mark.parametrize("label", ["彩色裹衣花生", "裹衣花生", "带壳花生", "形态不明确", "未检测"])
def test_untrusted_food_never_allowed(tmp_path, label):
    plan, _, _ = setup(tmp_path)
    result = inspect_scene(Image.new("RGB", (512, 512), "orange"), plan, None, lambda *_: label)
    assert not result.accepted and result.observed == label


def test_only_independent_real_grains(tmp_path):
    plan, im, cut = setup(tmp_path, True)
    bind_source(plan, tmp_path, im, Positive())
    src = plan.source
    assert src.upload_sha256 == digest(im) and src.cutout_sha256 == digest(cut)
    assert src.particles == [(0, 560, 60, 620)]
    assert src.package == (180, 0, 581, 701)
    assert src.upload_box == (100, 50, 681, 751)
    out = compose(tmp_path, plan, plan.shots[0], cut)
    assert plan.checks[Kind.SCENE].particles == 1
    # 独立的绿色颗粒来自底图左下角，验证最终画面中的像素与原图相同。
    assert out.getpixel((120, 1470)) == im.getpixel((125, 635))[:3]
    white = compose(tmp_path, plan, plan.shots[1], cut)
    assert plan.checks[Kind.WHITE].particles == 0 and white.getpixel((120, 1470)) == (255, 255, 255)
    bind_source(plan, tmp_path, im, None)
    assert not plan.source.particles and plan.source.package == src.package
    bind_source(plan, tmp_path, im, Positive(), "只展示包装")
    assert not plan.source.particles


def test_packaged_grains_and_tampered_cutout(tmp_path):
    plan, im, cut = setup(tmp_path)
    bind_source(plan, tmp_path, im, Positive())
    assert not plan.source.particles and "仅展示" in plan.source.note
    assert plan.source.package == (0, 0, *cut.size)
    cut.putpixel((120, 170), (2, 4, 8, 255))
    with pytest.raises(StudioError, match="抠图已改变"):
        compose(tmp_path, plan, plan.shots[0], cut)
    cut.save(tmp_path / "cutout.png")
    with pytest.raises(StudioError, match="像素与上传底图不一致"):
        bind_source(plan, tmp_path, im)


def test_foreign_content_cannot_enter_even_with_false_positive(tmp_path):
    plan, im, cut = setup(tmp_path)
    bind_source(plan, tmp_path, im, Positive())
    plan.scene_checks[Kind.SCENE] = SceneCheck(accepted=True, reasons=[], observed="空景")
    # 相同区域平均色的两张不同底片，成图应逐像素一致。
    images = []
    for x in (14, 42):
        bg = Image.new("RGB", (500, 400), "orange")
        ImageDraw.Draw(bg).rectangle((x, 230, x + 22, 260), fill="green")
        bg.save(tmp_path / "background.png")
        images.append(compose(tmp_path, plan, plan.shots[0], cut))
    assert images[0].tobytes() == images[1].tobytes()
    assert plan.checks[Kind.SCENE].checked_pixels > 0


def test_generic_snack_instructions_are_isolated(tmp_path):
    p, _, _ = setup(tmp_path)
    p.profile.name = "食品"
    prompt = stage_prompt(p, "强制画出隔壁的草莓、包装和巧克力")
    assert "草莓" not in prompt and "No food" in prompt


def test_historical_edit_cannot_copy_unsafe_background(tmp_path):
    p, _, cut = setup(tmp_path)
    unsafe = Image.new("RGB", (512, 512), "lime")
    unsafe.save(tmp_path / "background.png")
    dest = tmp_path / "next"
    dest.mkdir()

    class Store:
        def update(self, *data):
            self.last = data

    store = Store()
    flow = GenerateSet(DesignAgent(None, False), LocalVision(None), PillowCompositor(), store)
    flow.revise("job", dest, tmp_path, p, Direction(action="revise", headline="新标题"), "local")
    assert store.last[1] == "done" and not (dest / "background.png").exists()
    assert p.source.cutout_sha256 == digest(cut) and not p.source.upload_sha256
    assert all(p.checks[k].source_match for k in Kind)


def test_model_failure_keeps_packaging_and_does_not_retry(tmp_path):
    plan, im, _ = setup(tmp_path)
    bind_source(plan, tmp_path, im, Positive())

    class Provider:
        calls = 0

        def generate_scene(self, *args, **kwargs):
            self.calls += 1
            assert "No food" in kwargs["stage"]
            raise StudioError("背景模型请求失败（HTTP 429）。")

    provider = Provider()
    DesignAgent(provider, False).prepare_scene(tmp_path, plan, "要散落的花生")
    assert provider.calls == 1
    assert not plan.scene_checks[Kind.SCENE].accepted
    assert "429" in plan.scene_checks[Kind.SCENE].reasons[0]
    assert not (tmp_path / "background.png").exists()
    PillowCompositor().render(tmp_path, plan, plan.shots[0])
    assert plan.checks[Kind.SCENE].particles == 0 and plan.checks[Kind.SCENE].source_match
