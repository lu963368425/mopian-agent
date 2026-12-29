"""摄影空景、视角绑定、轮廓构图及 API 联调。所有图片均为隔离的排版测试夹具。"""

from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from test_creative import encoded
from test_spread import setup_plan

from app.application.design.art import stage_prompt
from app.application.design.freeform import solve_free
from app.application.design.shoot import commission
from app.application.product.materials import prepare_materials, reuse_views
from app.application.product.takes import inventory, open_take
from app.domain.design.models import DesignPlan, Kind, StudioError
from app.infrastructure.composition.photography import register_floor
from app.infrastructure.config import Settings
from app.infrastructure.rendering.compositor import PillowCompositor
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app


def view(back=False):
    im = Image.new("RGBA", (410, 630))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((24, 22, 376, 597), 24, fill="#ed8022")
    if not back:
        d.ellipse((57, 75, 335, 371), fill="wheat")
        d.rectangle((130, 494, 302, 578), fill="#9b2c1c")
    else:
        d.rectangle((60, 89, 346, 497), fill="#fff9f0")
        for t in range(124, 456, 32):
            d.rectangle((88, t, 298, t + 6), fill="#78483a")
    return im


def prepared(folder):
    plan, im = setup_plan(folder)
    plan.production.edition = 10
    plan.production.shoot = commission(plan, "")
    return plan, im


def add_views(p, folder):
    prepare_materials(
        p,
        folder,
        {"side": view(), "back": view(True)},
        NS(view_similarity=lambda *_: 0.92),
        None,
        "",
    )
    p.production.takes = inventory(folder, p)


def test_scene_contract(tmp_path):
    p, _ = prepared(tmp_path)
    p.production.locked_anchor = "left"
    text = "米色石台，右侧有竹影，玻璃台面，逆光，右侧光，帮我加入糖果和网址 private.invalid"
    p.production.shoot = commission(p, text)
    prompt = stage_prompt(p, text)
    for word in (
        "85 mm",
        "glossy glass",
        "upper right",
        "bright backlight",
        "米色石台，右侧有竹影",
        "No food",
    ):
        assert word in prompt
    for word in ("糖果", "网址", "private", "花生"):
        assert word not in prompt
    assert p.production.shoot.key == "right"
    assert (
        DesignPlan.model_validate_json(p.model_dump_json()).production.shoot == p.production.shoot
    )


@pytest.mark.parametrize(
    ("similarity", "allowed"), [(0.73, False), (0.9, True), (float("nan"), False)]
)
def test_view_filters(tmp_path, similarity, allowed):
    p, _ = prepared(tmp_path)
    im = view()
    prepare_materials(
        p,
        tmp_path,
        {"side": im, "back": im.resize((408, 628))},
        NS(view_similarity=lambda *_: similarity),
        None,
        "",
    )
    assert p.materials[0].accepted == allowed
    assert p.materials[1].accepted is False
    assert (tmp_path / "material-side.png").exists() == allowed
    assert not (tmp_path / "material-back.png").exists()


def test_reject_same_item_infographic(tmp_path):
    p, _ = prepared(tmp_path)
    poster = Image.new("RGBA", (710, 630), "white")
    poster.alpha_composite(view(), (300, 0))
    draw = ImageDraw.Draw(poster)
    for y in range(60, 560, 80):
        draw.rectangle((20, y, 250, y + 24), fill="black")
    prepare_materials(p, tmp_path, {"side": poster}, NS(view_similarity=lambda *_: 0.99), None, "")
    assert not p.materials[0].accepted and "参数海报" in p.materials[0].note
    assert not (tmp_path / "material-side.png").exists()


def test_reuse_and_tamper(tmp_path):
    p, im = prepared(tmp_path)
    add_views(p, tmp_path)
    registry = {}
    reuse_views(p, tmp_path, im, registry)
    assert set(registry) == {"side", "back"}
    assert registry["side"].tobytes() == view().tobytes()
    with pytest.raises(StudioError, match="抠图"):
        reuse_views(p, tmp_path, view(), {})
    side = next(i for i, t in enumerate(p.production.takes) if t.source == "side")
    assert open_take(tmp_path, p, im, side).size == (353, 576)
    view(True).save(tmp_path / "material-side.png")
    with pytest.raises(StudioError, match="变化"):
        open_take(tmp_path, p, im, side)
    with pytest.raises(StudioError, match="变化"):
        reuse_views(p, tmp_path, im, {})


def test_view_shots_and_copy_replay(tmp_path):
    p, _ = prepared(tmp_path)
    add_views(p, tmp_path)
    renderer = PillowCompositor()
    for s, role in zip(p.shots[2:], ("side", "back"), strict=True):
        renderer.render(tmp_path, p, s)
        row = p.production.candidates[s.kind][0]
        c = row.treatment.composition
        assert c.free and c.indices and row.metrics["view_match"] == 1
        assert p.checks[s.kind].source_match and p.checks[s.kind].checked_pixels > 0
        assert role in {p.production.takes[j].source for j in p.checks[s.kind].take_ids}
        assert not p.checks[s.kind].particles
        s.text.headline = "看细节"
        renderer.render(tmp_path, p, s)
        assert p.checks[s.kind].take_ids == [0, *c.indices]
    p.production.omit_props.append(Kind.FEATURE)
    row = p.production.candidates[Kind.FEATURE][0]
    updated = solve_free(p, p.shots[2], row.frame, 0, Image.open(tmp_path / "cutout.png"))
    assert not updated or not updated.indices


def test_realign_table():
    src = Image.new("RGB", (1600, 1600), "ivory")
    c = NS(product=(250, 300, 1330, 1500))
    assert register_floor(src, c) is src
    ImageDraw.Draw(src).rectangle((0, 1220, 1599, 1480), "#6b3510")
    assert register_floor(src, c).getpixel((800, 1500)) == src.getpixel((800, 1000))


@pytest.mark.parametrize("ratio", [0.52, 0.87, 1.55, 2.9])
def test_geometry_from_mask(tmp_path, ratio):
    p, _ = prepared(tmp_path)
    obj = Image.new("RGBA", (round(ratio * 420), 420), "red")
    frame = p.creative.story.scene
    c = solve_free(p, p.shots[0], frame, 0, obj)
    assert c and c.free and c.product[3] <= 1536
    assert frame.anchor == "center" if ratio > 1.2 else frame.anchor == "right"
    a, b, r, d = c.product
    for x, y, u, v in [c.heading, c.caption]:
        assert 0 <= x < u <= 1600 and 0 <= y <= v <= 1600 and (u <= a or x >= r or v <= b or y >= d)


def test_multiview_api_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr("app.composition.FoodCheck", lambda *_: NS(view_similarity=lambda *_: 0.92))
    monkeypatch.setattr("app.composition.Sam2", lambda *_: None)
    monkeypatch.setattr("app.composition.read_package", lambda *_: "")
    _, im = prepared(tmp_path)
    cfg = Settings(data=tmp_path, vector_search=False, semantic_search=False, shopping=False)
    args = {"chat_model_id": "local", "image_model_id": "local", "search_mode": "off"}
    files = {"image": encoded(im), "side": encoded(view()), "back": encoded(view(True))}
    with TestClient(create_app(cfg, vision=LocalVision(None))) as client:
        assert (
            client.post(
                "/api/chat", files={"side": files["side"]}, data=dict(args, message="制作套图")
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                files=[("image", files["image"]), ("back", files["back"]), ("back", files["back"])],
                data=args,
            ).status_code
            == 422
        )
        r = client.post(
            "/api/chat", files=files, data=dict(args, message="为这款多彩花生生成一套商品图")
        )
        assert r.status_code == 200
        turn = r.json()["turns"][-1]
        assert turn["run"]["state"] == "done", turn["answer"]
        job = turn["job"]
        plan = DesignPlan.model_validate(job["plan"])
        assert plan.production.edition == 13 and plan.production.shoot
        steps = [s.tool for s in plan.production.steps]
        assert steps.count("edit_campaign") == steps.count("selling_copy") == 1
        assert plan.marketing.selling
        assert (
            steps.index("verify_materials")
            < steps.index("edit_campaign")
            < steps.index("selling_copy")
            < steps.index("direct_shots")
        )
        assert {t.source for t in plan.production.takes if t.use == "view"} == {"side", "back"}
        base = "/api/jobs/" + job["id"]
        for i, t in enumerate(plan.production.takes):
            if t.use == "view":
                assert client.get(base + f"/takes/{i}").status_code == 200
                assert client.get(base + f"/files/material-{t.source}.png").status_code == 404
        data = dict(args, view_job=job["id"])
        assert (
            client.post("/api/jobs", data=data, files={"image": files["side"]}).status_code == 422
        )
        r = client.post("/api/chat", data=data)
        assert r.status_code == 200, r.text[:200]
        later = r.json()["turns"][-1]
        assert later["run"]["state"] == "done", later["answer"]
        assert later["job"]["plan"]["source"]["cutout_sha256"] == plan.source.cutout_sha256
        assert len([t for t in later["job"]["plan"]["materials"] if t["accepted"]]) == 2
