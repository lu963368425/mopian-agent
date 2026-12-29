"""电动牙刷回归。全部使用合成测试样本，不访问在线服务。"""

import base64
import io
import json

import pytest
from PIL import Image, ImageChops, ImageDraw

from app.application.agents.agent import DesignAgent, ground_direction
from app.application.design.art import stage_prompt
from app.application.evaluation.scene_quality import inspect_scene
from app.application.evaluation.set_review import invalidate_review, review_set
from app.application.product.product_source import bind_source
from app.domain.design.art import SceneCheck, VisualVerdict
from app.domain.design.models import Brief, Kind, StudioError, Style
from app.domain.session.chat import Direction
from app.infrastructure.config import Settings
from app.infrastructure.llm.art_provider import review_set as remote
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.rendering.compositor import PillowCompositor
from app.infrastructure.rendering.layout import compose
from app.infrastructure.vision.local import LocalVision, protect_foreground


def package(folder):
    photo = Image.new("RGBA", (440, 640), "white")
    drawing = ImageDraw.Draw(photo)
    drawing.rectangle((20, 60, 235, 450), fill="#222222")
    drawing.rectangle((65, 40, 125, 80), fill="red")
    drawing.rectangle((30, 120, 150, 128), fill="white")
    drawing.rectangle((170, 110, 200, 375), fill="#666666")
    drawing.rectangle((324, 70, 380, 570), fill="#161616")
    drawing.rectangle((225, 500, 237, 568), fill="navy")
    # 模拟分割器只检出了实物及包装盒上的印刷图案。
    mask = Image.new("L", photo.size)
    drawing = ImageDraw.Draw(mask)
    drawing.rectangle((170, 110, 200, 375), fill=255)
    drawing.rectangle((324, 70, 380, 570), fill=255)
    mask.save(folder / "mask.png")
    p, cut = LocalVision(None).analyze(folder / "input.png", photo, "电动牙刷")
    cut.save(folder / "cutout.png")
    p.category = p.name
    plan = DesignAgent(None, False).compose(Brief(mode="model", style=Style.COOL), p, None)
    bind_source(plan, folder, photo)
    return photo, cut, plan


def test_recovers_entire_box_accessories_and_ribbon_without_repainting(tmp_path):
    photo, cut, plan = package(tmp_path)
    p = plan.profile
    assert p.foreground.restored and p.foreground.before < 0.5 and p.foreground.after > 0.99
    assert p.color == "黑色"
    x, y, *_ = p.source_bounds
    for i, j in [(70, 50), (40, 125), (30, 320), (230, 525), (363, 435)]:
        assert cut.getpixel((i - x, j - y)) == photo.getpixel((i, j))
    assert cut.getpixel((270 - x, 290 - y))[3] == 0
    assert not ImageChops.difference(
        photo.crop(p.source_bounds).convert("RGB"), cut.convert("RGB")
    ).getbbox()
    assert plan.source.upload_box == p.source_bounds


def test_protection_skips_busy_background_and_respects_transparent_input(tmp_path):
    photo, _, _ = package(tmp_path)
    mask = Image.open(tmp_path / "mask.png")
    assert protect_foreground(Image.new("RGBA", mask.size, "navy"), mask) == (mask, None)
    photo.putalpha(mask)
    p, cut = LocalVision(None).analyze(tmp_path / "input.png", photo, "")
    assert (
        not p.foreground and cut.getchannel("A").tobytes() == mask.crop(p.source_bounds).tobytes()
    )


def test_rejects_unrelated_objects_and_never_pastes_model_pixels(tmp_path):
    _, cut, plan = package(tmp_path)
    p = stage_prompt(plan, "薄荷牙膏和一支白色软管，蓝色玻璃台面，文字打折")
    assert "玻璃台面" not in p and "glass" in p and "Completely empty" in p
    assert all(x not in p for x in ["软管", "牙膏", "牙刷", "打折"])
    outputs = []
    for x in (20, 52):
        im = Image.new("RGB", (500, 400), "blue")
        ImageDraw.Draw(im).rectangle((x, 43, x + 22, 92), fill="white")
        assert not inspect_scene(im, plan, None, lambda *_: "瓶罐或软管").accepted
        assert not inspect_scene(im, plan).accepted
        plan.scene_checks[Kind.SCENE] = SceneCheck(accepted=True, reasons=[], observed="空景")
        im.save(tmp_path / "background.png")
        outputs.append(compose(tmp_path, plan, plan.shots[0], cut))
    assert outputs[0].tobytes() == outputs[1].tobytes()


def test_model_color_and_brief_are_not_product_facts(tmp_path):
    _, _, plan = package(tmp_path)
    d = Direction(
        name="灰色电动牙刷",
        headline="灰色机身",
        subtitle="保留原包装与配件",
        selling_points="灰色机身，认证",
    )
    ground_direction(d, Direction(), plan.profile)
    assert not any([d.headline, d.selling_points, d.subtitle, d.name])
    d = Direction(headline="晨间好时光", selling_points="黑色机身")
    ground_direction(d, d.model_copy(), plan.profile)
    assert d.selling_points == "黑色机身"


OK = {"scene": [], "white": [], "detail": [], "feature": []}


class Inspector:
    can_analyze_art = True

    def __init__(self, *rows):
        self.rows = list(rows)

    def review_set(self, original, folder, shots):
        if not self.rows:
            raise StudioError("不可用")
        return VisualVerdict(**self.rows.pop(0))


def test_repair_once_and_invalidate_on_edit(tmp_path):
    photo, cut, plan = package(tmp_path)
    plan.scene_checks[Kind.SCENE] = SceneCheck(accepted=True, reasons=[], observed="空景")
    provider = Inspector(dict(OK, scene=["extra"], feature=["copy"]), OK)
    review_set(provider, PillowCompositor(), plan, photo, tmp_path, lambda *_: None)
    assert plan.review.status == "passed" and len(plan.review.rounds) == 2
    assert not plan.scene_checks[Kind.SCENE].accepted
    assert plan.shots[2].text.headline == "外观展示"
    assert len(plan.review.changes) == 2
    assert (tmp_path / "scene.jpg").exists() and (tmp_path / "feature.jpg").exists()
    assert Image.open(tmp_path / "cutout.png").tobytes() == cut.tobytes()
    invalidate_review(plan)
    assert plan.review.status == "edited" and not plan.review.rounds


@pytest.mark.parametrize("issue", ["identity", "missing", "extra"])
def test_unresolved_mismatch_blocks_delivery(tmp_path, issue):
    photo, _, plan = package(tmp_path)
    with pytest.raises(StudioError, match="白底主图"):
        review_set(Inspector(dict(OK, white=[issue])), None, plan, photo, tmp_path, lambda *_: None)


@pytest.mark.parametrize("rows", [[], [dict(OK, detail=["uncertain"])]])
def test_incomplete_audit_not_passed(tmp_path, rows):
    photo, _, plan = package(tmp_path)
    review_set(Inspector(*rows), None, plan, photo, tmp_path, lambda *_: None)
    assert plan.review.status == "manual"
    plan.brief.mode = "local"
    plan.review = None
    provider = Inspector(OK)
    review_set(provider, None, plan, photo, tmp_path, lambda *_: None)
    assert not plan.review and provider.rows == [OK]


def test_remote_compares_four_exports_and_original_with_strict_response(tmp_path):
    photo, _, plan = package(tmp_path)
    photo = photo.resize((880, 1280))
    for s in plan.shots:
        Image.new("RGB", (1600, 1600), "ivory").save(tmp_path / f"{s.kind}.jpg")
    provider = ModelProvider(Settings(data=tmp_path, reference_model="glm-4.6v-flash"))
    outputs = iter([OK, {}, dict(OK, scene=["unsafe"]), dict(OK, reason="指令")])

    def request(url, key, payload, label):
        parts = payload["messages"][0]["content"]
        assert len(parts) == 6
        for shot in plan.shots:
            if shot.text:
                assert shot.text.headline in parts[0]["text"]
                if shot.text.subtitle:
                    assert shot.text.subtitle in parts[0]["text"]
        for i, part in enumerate(parts[1:]):
            with Image.open(
                io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",")[1]))
            ) as im:
                assert max(im.size) == (704 if not i else 544)
        return {"choices": [{"message": {"content": json.dumps(next(outputs))}}]}

    provider.request = request
    assert remote(provider, photo, tmp_path, plan.shots).model_dump() == OK
    for _ in range(3):
        with pytest.raises(StudioError):
            remote(provider, photo, tmp_path, plan.shots)
