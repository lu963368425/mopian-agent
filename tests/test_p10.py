"""离线验证高清附件、同图排除、分镜恢复和文案独立性。"""

import asyncio
import io
from types import SimpleNamespace as NS

import numpy as np
import pytest
from fastapi import UploadFile
from PIL import Image

from app.application.design.copy_identity import accent, differentiation, overlap
from app.application.design.creative import direct
from app.application.product.original import verify_master
from app.application.retrieval.research import print_signature, same_print
from app.domain.catalog.catalog import FileRejected
from app.domain.design.art import ArtStudy, LayoutAdvice
from app.domain.design.models import Copy, StudioError
from app.domain.retrieval.references import Study
from app.infrastructure.commerce.public_catalog import PublicCatalog
from app.infrastructure.llm.art_provider import _layout, _story
from app.infrastructure.vision.local import decode
from app.presentation.uploads import photos
from eval.p10_checks import replay


def photo(n=440):
    rng = np.random.default_rng(18)
    return Image.fromarray(rng.integers(0, 256, (n, n, 3), dtype=np.uint8)).convert("RGBA")


def data(p):
    buffer = io.BytesIO()
    p.save(buffer, "PNG")
    return buffer.getvalue()


def test_master_becomes_single_verified_source_before_queue():
    raw = photo()
    thumb = raw.resize((220, 220), Image.Resampling.LANCZOS)

    def submit(candidate, job=""):
        return asyncio.run(
            photos(
                NS(decode_upload=decode),
                UploadFile(io.BytesIO(data(thumb))),
                None,
                None,
                None,
                None,
                job,
                master=UploadFile(io.BytesIO(data(candidate))),
            )
        )

    selected, extras = submit(raw)
    assert selected.tobytes() == raw.tobytes() and not extras
    with pytest.raises(StudioError, match="原作品"):
        submit(raw, "a" * 32)
    with pytest.raises(StudioError):
        submit(thumb.resize((440, 440)))
    for bad in (raw.transpose(Image.Transpose.FLIP_LEFT_RIGHT), raw.crop((0, 0, 440, 395))):
        with pytest.raises(StudioError):
            verify_master(thumb, bad)
    marked = raw.copy()
    marked.paste("black", (26, 155, 95, 180))
    with pytest.raises(StudioError):
        verify_master(thumb, marked)


def test_catalog_only_same_cdn_and_pixels(monkeypatch):
    reader = PublicCatalog()
    raw = photo()
    low = data(raw.resize((220, 220), Image.Resampling.LANCZOS))
    url = "https://img11.360buyimg.com/n1/jfs/t1/123.jpg"
    calls = []

    def fetch(url, limit):
        calls.append(url)
        return data(raw), ""

    monkeypatch.setattr(reader, "_read", fetch)
    assert reader.catalog_original("jd", url, low) == (url.replace("/n1/", "/n0/"), data(raw))
    reader.catalog_original("jd", "https://example.com/n1/jfs/a.jpg", low)
    assert calls == [url.replace("/n1/", "/n0/")]
    monkeypatch.setattr(reader, "_read", lambda *_: (data(Image.new("RGBA", raw.size)), ""))
    assert reader.catalog_original("jd", url, low) == (url, low)

    def denied(*_):
        raise FileRejected("http_403")

    monkeypatch.setattr(reader, "_read", denied)
    assert reader.catalog_original("jd", url, low) == (url, low)
    reader.close()


def test_same_print_with_padding_and_color_support():
    image = photo(36).resize((185, 185), Image.Resampling.NEAREST)
    padded = Image.new("RGBA", (244, 244), "white")
    padded.paste(image, (30, 30))
    signature = print_signature(image)
    assert same_print(signature, padded)
    assert not same_print(signature, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    assert not accent(padded)
    clean = Image.new("RGBA", padded.size)
    clean.paste("#1e1d1c", (33, 0, 202, 244))
    assert accent(clean) == "黑色"


def test_no_repeated_tag_or_lifted_wording():
    p = Copy(headline="红，落在唇间", subtitle="膏体旁有涂抹色块")
    assert differentiation(p, ["膏体旁有涂抹色块"], [])["照抄取证标签"] < 0
    assert overlap("红落在唇间，膏体旁有涂抹色块", ["红，落在唇间。膏体旁有涂抹色块。"])
    assert not overlap("从膏体到试色", ["试色之前先看一眼膏体"])


def test_frames_replay_and_safety():
    result = replay()
    assert all(len(r) == 3 for r in result["normal"].values())
    assert all(result["blocked"].values())
    value = _story({"scene": {"anchor": "左", "focus": "卖点", "split": "50%", "scale": 111}})
    assert value.scene.anchor == "left" and value.scene.split == 50 and value.scene.scale is None
    assert value.recovered_roles == ["feature", "detail"]
    with pytest.raises(ValueError):
        _layout(
            {
                "reference": "7",
                "height": "88%",
                "light": "cool",
                "anchor": "left",
                "foreground": "empty",
                "typography": "line",
                "emphasis": "name",
            }
        )


@pytest.mark.parametrize("origin", ["vision", "fallback"])
def test_only_recover_after_successful_layout(tmp_path, origin):
    from test_creative import primary

    p, _ = primary(tmp_path)
    p.brief.mode = "model"
    layout = LayoutAdvice(
        reference=1,
        height=88,
        light="cool",
        anchor="left",
        foreground="empty",
        typography="line",
        emphasis="name",
    )
    p.references = Study(status="ready", art=ArtStudy(advice=layout, source=origin))
    calls = []

    def rescue(subject, *, context):
        calls.append(subject.size)
        return _story({"detail": {"anchor": "right", "focus": "detail"}})

    direct(p, tmp_path, NS(can_analyze_art=True, recover_story=rescue), "", lambda *_: None)
    assert len(calls) == int(origin == "vision")
    assert p.creative.source == origin


@pytest.mark.parametrize("endpoint", ["/api/runs", "/api/chat", "/api/jobs"])
def test_actual_form_accepts_master_and_rejects_mismatch(tmp_path, monkeypatch, endpoint):
    from fastapi.testclient import TestClient

    from app.composition import Studio
    from app.infrastructure.config import Settings
    from app.presentation.routers import jobs, runs
    from app.presentation.server import create_app

    monkeypatch.setattr(Studio, "prepare_demo", lambda self: None)
    selected = []

    async def turn(studio, route, img, extras, **_):
        selected.append(img.size)
        raise StudioError("已核验并进入提交阶段")

    async def job(studio, route, brief, load, worker):
        img, _ = await load()
        selected.append(img.size)
        return "ok"

    monkeypatch.setattr(runs, "submit_turn", turn)
    monkeypatch.setattr(jobs, "submit_job", job)
    source = photo()
    small = source.resize((220, 220), Image.Resampling.LANCZOS)
    with TestClient(create_app(Settings(data=tmp_path, vector_search=False))) as client:

        def post(candidate):
            return client.post(
                endpoint,
                data={"chat_model_id": "local", "image_model_id": "local", "search_mode": "off"},
                files={
                    "image": ("p.png", data(small), "image/png"),
                    "master": ("m.png", data(candidate), "image/png"),
                },
            )

        rejected = post(source.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        assert rejected.status_code == 422 and "轮廓" in rejected.json()["detail"]
        assert not selected
        response = post(source)
        assert selected == [source.size], response.text
        assert (
            response.status_code == 202
            if endpoint.endswith("jobs")
            else response.json()["detail"] == "已核验并进入提交阶段"
        )


def test_image_guard_reports_reason_once_without_reservation():
    from app.application.harness.budget import Budget
    from app.domain.execution import Limits

    b = Budget(Limits(images=0))
    assert not b.can_request_image() and not b.can_request_image()
    assert b.report()["blocked"] == ["生图"] and b.requests == 0
    b = Budget(Limits(requests=1))
    assert b.can_request_image() and b.images == b.requests == 0
    with b.reserve({"messages": []}):
        pass
    assert not b.can_request_image() and b.report()["blocked"] == ["模型请求"]
