import io
import json

import httpx
import pytest
from PIL import Image, ImageDraw

from app.application.agents.agent import DesignAgent
from app.application.design.art import analyze_art, prepare_copy
from app.application.usecases.conversation import apply_direction
from app.domain.design.art import LayoutAdvice
from app.domain.design.models import Brief, Copy, DesignPlan, Kind, Profile, Style
from app.domain.retrieval.references import Sample, Study
from app.domain.session.chat import Direction
from app.infrastructure.config import Settings
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.rendering.layout import compose, placement

ADVICE = {
    "reference": 2,
    "anchor": "left",
    "height": 90,
    "light": "warm",
    "typography": "stack",
    "foreground": "food",
    "emphasis": "feature",
}


def prepared(folder):
    im = Image.new("RGBA", (250, 480), "orange")
    im.save(folder / "cutout.png")
    for n in range(2):
        Image.new("RGB", (240, 240), ("red", "blue")[n]).save(folder / f"reference-{n}.jpg")
    profile = Profile(
        name="坚果炒货花生",
        category="小零食",
        color="暖棕色",
        method="test",
        source="test",
        original_size=im.size,
    )
    plan = DesignAgent(None, False).compose(Brief(mode="model", style=Style.WARM), profile, None)
    sample = Sample(
        store="店",
        title="不要复制竞品文案",
        url="https://example.com/other",
        position="居中",
        span=74,
        tone="柔和暖调",
        color="#fff",
        writing="简短命名",
        copy_source="标题",
        ocr_lines=0,
        library="subject",
    )
    plan.references = Study(
        status="ready",
        category="小零食",
        samples=[sample, sample.model_copy(update={"library": "design", "ocr_lines": 3})],
        lighting="柔和暖调",
        copy_type="简短命名",
    )
    return im, plan


def adapter(tmp_path, handler):
    cfg = Settings(
        data=tmp_path,
        reference_url="https://test.invalid/chat/completions",
        reference_model="glm-4.6v-flash",
        reference_key="ref-test",
        image_url="https://test.invalid/images/generations",
        image_key="image-test",
        image_model="glm-image",
        edit_url="https://test.invalid/multimodal-generation/generation",
        edit_model="qwen-image-edit-plus",
        edit_key="edit-test",
    )
    return ModelProvider(cfg, httpx.MockTransport(handler))


def test_reference_analysis_also_plans_the_set(tmp_path):
    from app.application.design.creative import direct
    from app.application.product.product_source import bind_source
    from app.infrastructure.rendering.edition import select_layout

    im, plan = prepared(tmp_path)
    plan.brief.auto_style = True
    story = {
        "family": "snack",
        "prop": "boat",
        "scene": {"setting": "comic", "anchor": "left", "focus": "occasion"},
        "feature": {"setting": "sunlit", "anchor": "right", "focus": "feature"},
        "detail": {"setting": "botanical", "anchor": "left", "focus": "detail"},
    }
    calls = []

    def respond(req):
        parts = json.loads(req.content)["messages"][0]["content"]
        calls.append(len(parts))
        assert "story" in parts[0]["text"]
        assert "本地设计资料" in parts[0]["text"] and "light_axis" in parts[0]["text"]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(dict(ADVICE, story=story))}}]}
        )

    provider = adapter(tmp_path, respond)
    analyze_art(plan.references, im, tmp_path, provider)
    bind_source(plan, tmp_path)
    direct(plan, tmp_path, provider, "", lambda *_: None)
    assert plan.creative.source == "vision" and plan.creative.story.prop == "none"
    assert plan.references.art.advice.story.prop == "boat"
    select_layout(tmp_path, plan, plan.shots[0], im)
    assert calls == [4]
    assert all(row.setting == "comic" for row in plan.creative.options["scene"])


def test_multimodal_route_and_referenced_scene(tmp_path):
    im, plan = prepared(tmp_path)
    calls = []

    def handle(req):
        calls.append(req.method)
        if req.method == "GET":
            assert "authorization" not in req.headers
            raw = io.BytesIO()
            Image.new("RGB", (640, 640), "orange").save(raw, "PNG")
            return httpx.Response(200, content=raw.getvalue())
        data = json.loads(req.content)
        assert "不要复制竞品文案" not in str(data) and "example.com" not in str(data)
        if data["model"] == "glm-4.6v-flash":
            assert req.headers["authorization"] == "Bearer ref-test"
            assert len(data["messages"][0]["content"]) == 4
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(ADVICE)}}]}
            )
        assert req.headers["authorization"] == "Bearer edit-test"
        content = data["input"]["messages"][0]["content"]
        assert len(content) == 3 and "top right" in content[-1]["text"]
        assert all(c["image"].startswith("data:image/jpeg;base64,") for c in content[:2])
        return httpx.Response(
            200,
            json={
                "output": {
                    "choices": [
                        {"message": {"content": [{"image": "https://media.invalid/test.jpg"}]}}
                    ]
                }
            },
        )

    p = adapter(tmp_path, handle)
    analyze_art(plan.references, im, tmp_path, p)
    analyze_art(plan.references, im, tmp_path, p)
    assert plan.references.art.source == "vision"
    assert plan.references.art.advice.anchor == "left"
    DesignAgent(p, False, food_check=lambda *_: "空景").prepare_scene(tmp_path, plan)
    assert calls == ["POST", "POST", "GET"] and (tmp_path / "background.png").exists()
    registry = ModelRegistry(p.cfg)
    assert not registry.resolve("local").settings.reference_key
    assert "edit-test" not in repr(registry.resolve("auto").settings)


@pytest.mark.parametrize(
    "bad",
    [None, dict(ADVICE, reference=3), dict(ADVICE, headline="全网第一"), dict(ADVICE, height=300)],
)
def test_rejected_advice_and_no_charge_retry(tmp_path, bad):
    im, plan = prepared(tmp_path)
    calls = []

    def handle(request):
        calls.append(request.url.path)
        if not bad or len(calls) > 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(bad)}}]})

    p = adapter(tmp_path, handle)
    analyze_art(plan.references, im, tmp_path, p)
    assert plan.references.art.source == "fallback" and plan.references.art.advice.reference == 2
    DesignAgent(p, False).prepare_scene(tmp_path, plan)
    assert len(calls) == 2 and "本地" in plan.background
    assert "全网第一" not in plan.model_dump_json()


def test_ocr_copy_preserves_explicit_requests(tmp_path):
    im, plan = prepared(tmp_path)
    analyze_art(plan.references, im, tmp_path)
    prepare_copy(plan, tmp_path, lambda _: "多彩花生 粒粒香脆 一个都不想放过 0脂肪 99元 最强")
    assert plan.profile.name == "多彩花生"
    assert plan.shots[0].text.headline == "粒粒香脆"
    assert plan.shots[2].text.headline == "一个都不想放过"
    assert "多彩花生" not in str(plan.shots)
    assert "0脂肪" not in plan.model_dump_json()
    apply_direction(plan, Direction(headline="分享时刻", subtitle=""))
    assert plan.shots[0].text == Copy(headline="分享时刻")
    apply_direction(plan, Direction(target="feature", hide_text=True))
    assert plan.shots[2].text is None and plan.shots[1].text is None


@pytest.mark.parametrize("size", [(480, 240), (240, 480), (400, 400), (80, 800)])
def test_layout_clearance(size, tmp_path):
    _, plan = prepared(tmp_path)
    im = Image.new("RGBA", size, "purple")
    analyze_art(plan.references, im, tmp_path)
    plan.shots[0].text = Copy(headline="测" * 16, subtitle="文" * 36)
    canvas = compose(tmp_path, plan, plan.shots[0], im)
    check = plan.checks[Kind.SCENE]
    assert check.source_match and check.contrast >= 4.5
    assert min(check.bounds[:2]) >= 48 and max(check.bounds[2:]) <= 1552
    assert canvas.size == (1600, 1600) and check.long_edge >= 0.7
    assert DesignPlan.model_validate_json(plan.model_dump_json()) == plan


def test_reflow_and_recrop(tmp_path):
    _, plan = prepared(tmp_path)
    assert (
        placement(
            (200, 390), Kind.SCENE, LayoutAdvice(**dict(ADVICE, height=70)), plan.shots[0].text
        ).attempts
        == 2
    )
    im = Image.new("RGBA", (480, 480))
    ImageDraw.Draw(im).ellipse((0, 0, 479, 479), outline="green", width=40)
    compose(tmp_path, plan, plan.shots[-1], im)
    assert plan.checks[Kind.DETAIL].attempts == 2
    white = compose(tmp_path, plan, plan.shots[1], im)
    assert white.getpixel((0, 0)) == (255, 255, 255)
    assert plan.checks[Kind.WHITE].long_edge == 0.94


def test_second_reference_and_background_rejection(tmp_path):
    im, plan = prepared(tmp_path)
    plan.references.samples[0].library = "design"
    calls = []

    def handle(req):
        calls.append(req.method)
        if req.method == "POST":
            parts = json.loads(req.content)["input"]["messages"][0]["content"]
            assert len(parts) == 4 and parts[1]["image"] != parts[2]["image"]
            return httpx.Response(
                200,
                json={
                    "output": {
                        "choices": [
                            {"message": {"content": [{"image": "https://media.invalid/flat.jpg"}]}}
                        ]
                    }
                },
            )
        buf = io.BytesIO()
        Image.new("RGB", (600, 600), "white").save(buf, "JPEG")
        return httpx.Response(200, content=buf.getvalue())

    p = adapter(tmp_path, handle)
    analyze_art(plan.references, im, tmp_path)
    agent = DesignAgent(p, False)
    agent.prepare_scene(tmp_path, plan)
    assert "本地" in plan.background and not (tmp_path / "background.png").exists()
    assert calls == ["POST", "GET"]
    agent.package_reader = lambda _: "坚果炒货花生"
    assert not agent.accept_background(im, plan)


def flash_provider(tmp_path, handler):
    cfg = Settings(
        data=tmp_path,
        reference_url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
        reference_model="glm-4.6v-flash",
        reference_key="test-credential",
    )
    return ModelProvider(cfg, httpx.MockTransport(handler))


def test_flash_busy_retry_preserves_original_reference_number(tmp_path, monkeypatch):
    im, plan = prepared(tmp_path)
    calls, waits, steps = [], [], []
    monkeypatch.setattr("app.infrastructure.llm.art_provider.time.sleep", waits.append)

    def handler(req):
        parts = json.loads(req.content)["messages"][0]["content"]
        calls.append(parts)
        if len(calls) == 1:
            return httpx.Response(
                429,
                json={"error": {"code": "1305", "message": "secret detail"}},
                headers={"Retry-After": "4"},
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(dict(ADVICE, reference=1))}}]}
        )

    analyze_art(
        plan.references,
        im,
        tmp_path,
        flash_provider(tmp_path, handler),
        lambda _, s: steps.append(s),
    )
    art = plan.references.art
    assert art.source == "vision" and art.advice.reference == 2 and not art.corrected
    assert waits == [4] and "1305" in steps[-1]
    assert calls[1][1:] == [calls[0][1], calls[0][3]]
    assert [a.references for a in art.attempts] == [[1, 2], [2]]
    assert [a.result for a in art.attempts] == ["HTTP 429 / 1305", "成功"]
    assert "secret detail" not in plan.model_dump_json()


@pytest.mark.parametrize(
    ("code", "wait", "count"),
    [
        (1302, "", 3),
        ("1305", "", 3),
        (1305, "60", 1),
        (1113, "", 1),
        (1310, "", 1),
        (1308, "", 1),
        ("private-value", "", 1),
    ],
)
def test_flash_retry_is_bounded_and_sanitized(tmp_path, monkeypatch, code, wait, count):
    im, plan = prepared(tmp_path)
    waits = []
    monkeypatch.setattr("app.infrastructure.llm.art_provider.time.sleep", waits.append)

    def handler(req):
        return httpx.Response(
            429,
            json={"error": {"code": code, "message": "private-message"}},
            headers={"Retry-After": wait},
        )

    analyze_art(plan.references, im, tmp_path, flash_provider(tmp_path, handler))
    art = plan.references.art
    assert art.source == "fallback" and len(art.attempts) == count
    assert waits == [2, 6][: count - 1]
    assert "HTTP 429" in plan.references.composition
    assert "private" not in plan.model_dump_json()


def test_edit_model_without_references_only_sends_subject(tmp_path):
    _, plan = prepared(tmp_path)
    plan.references = None
    requests = []

    def handle(req):
        requests.append(req.method)
        if req.method == "GET":
            raw = io.BytesIO()
            Image.new("RGB", (640, 640), "orange").save(raw, "PNG")
            return httpx.Response(200, content=raw.getvalue())
        payload = json.loads(req.content)
        assert payload["model"] == "qwen-image-edit-plus"
        assert req.headers["authorization"] == "Bearer edit-test"
        content = payload["input"]["messages"][0]["content"]
        assert len(content) == 2 and "image" in content[0] and "图二" not in content[-1]["text"]
        return httpx.Response(
            200,
            json={
                "output": {
                    "choices": [
                        {"message": {"content": [{"image": "https://media.invalid/scene.jpg"}]}}
                    ]
                }
            },
        )

    provider = adapter(tmp_path, handle)
    route = ModelRegistry(provider.cfg).combine("local", "edit", "off")
    assert not route.settings.image_key and not route.settings.reference_key
    DesignAgent(
        ModelProvider(route.settings, provider.transport), False, food_check=lambda *_: "空景"
    ).prepare_scene(tmp_path, plan)
    assert requests == ["POST", "GET"] and (tmp_path / "background.png").exists()
