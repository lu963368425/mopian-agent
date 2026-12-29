"""No models, provider credentials or business storage required."""

import io
import socket
from types import SimpleNamespace as Row

import numpy as np
import pytest
from PIL import Image

from app.application.agents.planning import Graph, reflect
from app.application.harness import Harness
from app.domain.design.models import StudioError
from app.infrastructure.inference import client, engine
from app.infrastructure.vector.quality_cache import QualityCache
from eval.plan_probe import cases


class Encoder:
    def __init__(self):
        self.calls = []

    def images(self, pics):
        self.calls.append(len(pics))
        return np.array([[im.getpixel((0, 0))[0]] * 512 for im in pics], dtype="f")

    def texts(self, words):
        return np.ones((len(words), 512), dtype="f")


def enqueue(model, *nums):
    return model.submit(
        {"op": "clip", "sizes": [[1, 1]] * len(nums)}, b"".join(bytes([n, 0, 0]) for n in nums)
    )


def unpack(future):
    return np.frombuffer(future.result(timeout=1)[1], dtype="<f4").reshape(-1, 512)[:, 0].tolist()


def test_coalescing_order_versions_and_width():
    fake = Encoder()
    model = engine.Engine(window_ms=0, batch_size=4, loader=lambda _: fake)
    a = enqueue(model, 8, 2)
    b = enqueue(model, 1, 8)
    model.tick()
    assert fake.calls == [3] and model.counts["cross_request_forwards"] == 1
    assert model.counts["coalesced"] == 1 and unpack(a) == [8, 2] and unpack(b) == [1, 8]
    c = enqueue(model, 2, 8)
    model.tick()
    assert unpack(c) == [2, 8] and model.counts["image_hits"] == 2 and fake.calls == [3]
    model.versions["clip"] = "new"
    d = enqueue(model, 8, 4, 5, 6, 7)
    model.tick()
    assert unpack(d) == [8, 4, 5, 6, 7] and fake.calls == [3, 4, 1]
    for _ in range(2):
        q = model.submit({"op": "clip_text", "texts": ["词一", "词二"]}, b"")
        model.tick()
        assert unpack(q) == [1, 1]
    assert model.counts["text_hits"] == 2 and model.counts["loads_clip"] == 1


def test_queue_cancellation_and_bad_result_does_not_poison_cache():
    fake = Encoder()
    fake.images = lambda pics: np.full((len(pics), 512), np.nan)
    model = engine.Engine(window_ms=0, loader=lambda _: fake)
    a, b = enqueue(model, 1), enqueue(model, 2)
    assert a.cancel()
    model.tick()
    assert a.cancelled()
    with pytest.raises(ValueError):
        b.result(timeout=1)
    assert not model.cache.data
    del fake.images
    c = enqueue(model, 2)
    model.tick()
    assert unpack(c) == [2]


def test_cache_limits_ttl_and_copy(monkeypatch):
    clock = [10]
    monkeypatch.setattr(engine, "time", Row(monotonic=lambda: clock[0]))
    cache = engine.Features(8, ttl=2)
    v = np.array([1.0], dtype="f")
    cache.put("a", v)
    v[0] = 2
    cache.put("b", v)
    assert cache.get("a")[0] == 1
    cache.put("c", v)
    assert cache.get("b") is None and cache.size == 8
    clock[0] += 3
    assert cache.get("c") is None and cache.get("a") is None and cache.size == 0
    cache.put("d", np.ones(50))
    assert not cache.data


@pytest.mark.parametrize(
    "meta,body",
    [
        ({"op": "clip", "sizes": [[3, 4]]}, b"bad"),
        ({"op": "pair", "sizes": [[-1, -1]]}, b"xxx"),
        ({"op": "ocr", "sizes": [[1, 1], [1, 1]]}, b"xxxxxx"),
        ({"op": "clip_text", "texts": [False]}, b""),
        ({"op": "custom"}, b""),
    ],
)
def test_reject_malformed_input(meta, body):
    with pytest.raises(ValueError):
        engine.check(meta, body)


def test_framing_and_reject_large_payload():
    a, b = socket.socketpair()
    with a, b:
        client.send(a, {"ok": True}, b"pixels")
        assert client.receive(b) == ({"ok": True}, b"pixels")
        a.sendall(client.HEADER.pack(1, client.MAX_BYTES + 1))
        with pytest.raises(ValueError):
            client.receive(b)


def test_local_fallback_and_custom_roots(tmp_path, monkeypatch):
    monkeypatch.setenv(client.ENV, str(tmp_path / "absent"))
    calls = []

    def make(root):
        assert client.bind("clip", root, make) is None
        calls.append(1)
        return Encoder()

    assert client.bind("clip", tmp_path, make) is None
    remote = client.bind("clip", client.MODELS / client.DIRS["clip"], make)
    for _ in range(2):
        assert remote("clip", [Image.new("RGB", (1, 1), "red")])[0, 0] == 255
    assert calls == [1] and not client.LOCAL.get()


def test_ephemeral_gallery_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(client.ENV, str(tmp_path / "fake.sock"))
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "blue").save(buf, format="JPEG")
    args = (buf.getvalue(), "digest", [0, 0, 0], 0.0, 0.0)
    first = QualityCache()
    expected = first.score(*args)
    first.publish()
    second = QualityCache()
    assert tuple(second.score(*args)) == expected
    second.score(*args[:-1], 0.123)
    assert second.hits == 1 and second.count == 2
    second.path.write_text("{")
    assert not QualityCache().rows


def test_graph_checkpoint_and_legacy_state():
    graph = Graph()
    graph.add("a")
    graph.add("b", "a")
    with pytest.raises(StudioError):
        graph.add("b")
    with pytest.raises(StudioError):
        graph.add("c", "d")
    assert graph.ready(set()) == ["a"] and graph.ready({"a"}) == ["b"]
    h = Harness(Row())
    turn = Row(vector_pending=[], sources=[], batch=None, hits=[])
    reflect(turn, "search_designs", {"候选图数": 0}, h)
    assert h.audit().planning[0]["code"] == "empty"
    saved = h.snapshot()
    other = Harness(Row())
    other.restore(saved)
    assert other.audit().planning == h.audit().planning
    saved.pop("planning")
    other.restore(saved)
    assert other.audit().planning == []
    for i in range(45):
        other.record("check", str(i))
    assert len(other.audit().planning) == 32


def test_controlled_policies():
    for name, observed, expected in cases():
        assert observed == expected, name


def test_supervisor_rebinds_after_process_exit(monkeypatch):
    import os
    from pathlib import Path

    from app.infrastructure.inference.host import Host

    if not os.getenv("MOPIAN_TEST_REDIS"):
        pytest.skip("私有 Unix socket 实验随真实队列集成测试一起启用")
    monkeypatch.setenv(client.ENV, "previous")
    with Host() as host:
        path = Path(host.path)
        assert path.parent.stat().st_mode & 0o777 == 0o700
        proc = host.process
        proc.terminate()
        proc.wait(5)
        host.supervise()
        assert proc is not host.process and host.stats()["entries"] == 0
        assert client.request(str(path), {"op": "stats"})[0]["bytes"] == 0
        with pytest.raises(OSError):
            client.request(str(path), {"op": "unknown"})
        assert host.stats()["entries"] == 0
    assert not path.parent.exists() and os.getenv(client.ENV) == "previous"
