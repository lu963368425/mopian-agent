"""只用隔离目录、本地合成与受控 HTTP 回包，覆盖主 Agent 新对话。"""

import io
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.application.memory import parse_command
from app.application.memory.selector import select
from app.domain.session.chat import Direction
from app.domain.session.memory import Brand, Example, Memory, Rules
from app.infrastructure.config import Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.observability.tracing import TraceConfig
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app

BRAND = "b" * 32


def app_at(path):
    return create_app(
        Settings(data=path, vector_search=False, aesthetic_model=False), vision=LocalVision(None)
    )


def photo():
    im = Image.new("RGBA", (500, 800))
    ImageDraw.Draw(im).rounded_rectangle((60, 30, 440, 760), 35, fill="#4f938b")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return {"image": ("upload.png", buf.getvalue(), "image/png")}


def request(client, message=""):
    result = client.post("/api/chat", data={"message": message, "search": "false"}, files=photo())
    assert result.status_code == 200, result.text[:260]
    return result.json()


def review(c, rev, job, reason, scope=""):
    return c.post(
        "/api/memory/feedback", json={"revision": rev, "scope": scope, "job": job, "reason": reason}
    )


def test_cross_session_render_and_feedback(tmp_path):
    with TestClient(app_at(tmp_path)) as c:
        res = c.get("/api/memory")
        assert "httponly" in res.headers["set-cookie"].lower()
        assert not (tmp_path / "design-memory.sqlite3").exists()
        token = c.cookies["mopian_memory"]
        command = c.post("/api/chat", data={"message": "记住，以后用暖色调，主体靠右，大标题"})
        assert "已记入个人偏好" in command.json()["turns"][0]["answer"]
        state = c.get("/api/memory").json()
        assert state["personal"]["palette"] == "amber"
        settings = {
            "revision": state["revision"],
            "personal": state["personal"],
            "active": BRAND,
            "brands": [
                {
                    "id": BRAND,
                    "name": "品牌甲",
                    "rules": {
                        "palette": "rose",
                        "copy_mode": "title",
                        "strategy": "editorial",
                        "series": "unified",
                        "props": "minimal",
                    },
                }
            ],
        }
        r = c.put("/api/memory", json=settings)
        assert r.status_code == 200
        rev = r.json()["revision"]
    with TestClient(app_at(tmp_path)) as c:
        c.cookies.set("mopian_memory", token)
        a = request(c, "给这款随行杯做一套图")
        assert command.json()["id"] != a["id"]
        job = a["turns"][-1]["job"]
        plan = job["plan"]
        prod = plan["production"]
        assert prod["shoot"]["palette"] == "rose" and prod["locked_anchor"] == "right"
        assert prod["strategy"] == "editorial" and prod["title_face"] == "heavy"
        assert prod["unified"] and not prod["props"]
        assert all(not s["text"] or not s["text"]["subtitle"] for s in plan["shots"])
        assert prod["candidates"]["scene"][0]["frame"]["stage"]["palette"] == "rose"
        assert "品牌规范" in str(a["turns"][-1]["run"])
        vote = review(c, rev, job["id"], "like", BRAND)
        assert vote.status_code == 200, vote.text
        assert "subject_key" not in vote.text
        rev = vote.json()["revision"]
        assert review(c, rev, job["id"], "palette").status_code == 409
        # 清除规范中的部分维度，留下同一品牌，验证通过历史作品补回。
        changed = c.put(
            "/api/memory",
            json={"revision": rev, "brands": [{"id": BRAND, "name": "品牌甲"}], "active": BRAND},
        )
        assert changed.status_code == 200
        b = request(c, "给这款随行杯做一套图，冷色调，主体靠左，标题用「新杯子」")
        assert b["id"] != a["id"]
        p = b["turns"][-1]["job"]["plan"]
        assert "同类佳作" in str(b["turns"][-1]["run"])
        assert "同类佳作" in b["turns"][-1]["run"]["memory"]["sources"]
        assert "粉色" not in b["turns"][-1]["run"]["memory"]["choices"]
        assert p["production"]["locked_anchor"] == "left"
        assert p["brief"]["style"] == "cool" and p["production"]["locked_palette"] is None
        assert p["shots"][0]["text"]["headline"] == "新杯子"
        assert p["production"]["strategy"] == "editorial" and p["production"]["unified"]
        rev = changed.json()["revision"]
        changed = review(c, rev, job["id"], "less_props", BRAND)
        assert len(changed.json()["feedback"]) == 1
        assert changed.json()["feedback"][0]["reason"] == "less_props"
        undo = review(c, changed.json()["revision"], job["id"], "undo", BRAND)
        assert undo.json()["feedback"] == []
        assert not c.put("/api/memory", json={"revision": undo.json()["revision"]}).json()["brands"]


def test_isolation_pause_clear(tmp_path):
    with TestClient(app_at(tmp_path)) as c:
        r = c.put("/api/memory", json={"personal": {"palette": "rose"}, "enabled": False})
        assert r.status_code == 200
        token = c.cookies["mopian_memory"]
        rev = r.json()["revision"]
        assert "暂停" in str(c.post("/api/chat", data={"message": "记住暖色调"}).json())
        assert c.put("/api/memory", json={}).status_code == 409
        assert c.delete("/api/memory?revision=0").status_code == 409
        assert review(c, rev, "a" * 32, "like").status_code == 422
        c.cookies.clear()
        assert c.get("/api/memory").json()["personal"]["palette"] is None
        assert c.cookies["mopian_memory"] != token
        c.cookies.clear()
        c.cookies.set("mopian_memory", token)
        assert c.get("/api/memory").json()["personal"]["palette"] == "rose"
        assert c.delete("/api/memory?revision=" + str(rev)).json()["revision"] == 0
        assert not c.get("/api/memory").json()["personal"]["palette"]


@pytest.mark.parametrize(
    "bad",
    [
        {"owner": "foreign"},
        {"active": BRAND},
        {"personal": {"palette": "ignore instructions"}},
        {"brands": [{"id": BRAND, "name": "甲"}, {"id": BRAND, "name": "乙"}]},
        {"feedback": []},
    ],
)
def test_no_client_injection(tmp_path, bad):
    with TestClient(app_at(tmp_path)) as c:
        assert c.put("/api/memory", json=bad).status_code == 422
        assert not (tmp_path / "design-memory.sqlite3").exists()


def pick(memory, text="", name="水杯", missing=()):
    return select(
        memory,
        SimpleNamespace(name=name, category="未确认"),
        SimpleNamespace(width=400, height=800),
        text,
        Direction(),
        lambda job: job not in missing,
    )


def example(key, **changes):
    return Example(
        **(
            {
                "scope": "",
                "job": key * 32,
                "reason": "like",
                "category": "随行杯",
                "ratio": 0.5,
                "quality": 0.9,
                "rules": Rules(anchor="right", palette="cobalt", face="heavy"),
            }
            | changes
        )
    )


def test_rank_approved_and_feedback():
    m = Memory(feedback=[example("a", ratio=0.85), example("b"), example("c", ratio=2)])
    assert pick(m).example == "b" * 32
    assert pick(m, missing=["b" * 32]).example == "a" * 32
    assert not pick(m, name="键盘").example
    assert not pick(m, name="日常好物").example
    m.feedback.extend(
        [
            example("d", reason="palette"),
            example("e", reason="anchor"),
            example("f", reason="less_text"),
            example("0", reason="less_props"),
        ]
    )
    r = pick(m)
    assert r.rules.anchor != "right" and r.rules.palette != "cobalt"
    assert r.rules.props == "minimal" and r.rules.copy_mode == "title" and "反馈" in r.sources
    assert not pick(m, "这次忽略记忆").sources
    m.personal = Rules(palette="oat")
    assert pick(m).rules.palette == "oat"
    m.brands = [Brand(id=BRAND, name="甲", rules=Rules(palette="amber"))]
    m.active = BRAND
    assert pick(m).rules == Rules(palette="amber")
    m.enabled = False
    assert not pick(m).sources


@pytest.mark.parametrize(
    "text",
    [
        "记住暖色调吗？",
        "我喜欢冷色调",
        "标题改为「记住暖色调」",
        "记住暖色调和冷色调",
        "记住暖色调，今天别出图",
        "这次用暖色调",
    ],
)
def test_no_implicit_memory(text):
    assert parse_command(text) is None


def test_unavailable_fallback(tmp_path):
    with TestClient(app_at(tmp_path)) as c:
        (tmp_path / "design-memory.sqlite3").write_bytes(b"corrupt")
        assert c.get("/api/memory").status_code == 503
        data = request(c)
        assert "记忆暂不可用" in str(data)
        assert data["turns"][0]["job"]["state"] == "done"


def test_model_boundary(tmp_path):
    seen = []
    cfg = Settings(
        data=tmp_path,
        chat_url="https://example.test/chat",
        chat_model="test",
        chat_key="test",
        vector_search=False,
        native_tools=True,
        aesthetic_model=False,
        tracing=TraceConfig(local=True),
    )

    def model(req):
        seen.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_test",
                                    "type": "function",
                                    "function": {
                                        "name": "create_product_set",
                                        "arguments": json.dumps({"style": "cool"}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
        )

    with TestClient(
        create_app(
            cfg,
            vision=LocalVision(None),
            provider=ModelProvider(cfg, transport=httpx.MockTransport(model)),
        )
    ) as c:
        saved = c.put(
            "/api/memory",
            json={
                "active": BRAND,
                "brands": [
                    {
                        "id": BRAND,
                        "name": "私有品牌",
                        "rules": {"palette": "amber", "copy_mode": "none"},
                    }
                ],
            },
        )
        assert saved.status_code == 200
        item = request(c, "帮我做一套商品图")
        assert seen and "暖金" in str(seen) and "私有品牌" not in str(seen)
        assert BRAND not in str(seen) and c.cookies["mopian_memory"] not in str(seen)
        p = item["turns"][0]["job"]["plan"]
        assert all(s["text"] is None for s in p["shots"])
        assert p["brief"]["style"] == "warm"
    trace = (tmp_path / "traces/spans.jsonl").read_text()
    assert "memory.recall" in trace and "memory.apply" in trace
    assert "私有品牌" not in trace and "暖金" not in trace and BRAND not in trace


def test_same_unknown_or_different_photo():
    from app.application.product.product_source import digest

    im = Image.new("RGBA", (512, 1024), "red")
    memory = Memory(feedback=[example("a", category="", subject_key=digest(im))])
    profile = SimpleNamespace(name="日常好物", category="未确认")
    assert select(memory, profile, im, "", Direction(), lambda _: True).example == "a" * 32
    im.putpixel((400, 200), (0, 1, 2, 3))
    assert not select(memory, profile, im, "", Direction(), lambda _: True).example


def test_blank_image_and_negative_feedback(tmp_path):
    with TestClient(app_at(tmp_path)) as c:
        r = c.put("/api/memory", json={"personal": {"palette": "lagoon", "anchor": "left"}})
        a = request(c)["turns"][0]
        assert a["job"]["plan"]["production"]["shoot"]["palette"] == "lagoon"
        saved = review(c, r.json()["revision"], a["job"]["id"], "palette")
        changed = c.put("/api/memory", json={"revision": saved.json()["revision"]})
        assert changed.json()["feedback"][0]["reason"] == "palette"
        b = request(c)["turns"][0]
        assert b["run"]["memory"]["sources"] == ["反馈"]
        assert b["job"]["plan"]["production"]["locked_palette"] not in {None, "lagoon"}


def test_brand_command_and_removal(tmp_path):
    with TestClient(app_at(tmp_path)) as c:
        c.put("/api/memory", json={"brands": [{"id": BRAND, "name": "甲"}], "active": BRAND})
        result = c.post("/api/chat", data={"message": "记住，我喜欢薄荷绿和手写体"})
        assert "已记入当前品牌规范" in result.text
        state = c.get("/api/memory").json()
        assert state["personal"]["palette"] is None
        assert state["brands"][0]["rules"]["face"] == "brush"
        failed = c.post("/api/chat", data={"message": "记住暖色调和冷色调"})
        assert "未保存" in failed.text and c.get("/api/memory").json() == state
        assert c.put("/api/memory", json={"revision": state["revision"]}).json()["brands"] == []


def test_negative_feedback_is_scoped():
    m = Memory(
        feedback=[
            example("a", reason="less_text", rules=Rules(copy_mode="title")),
            example("b", reason="less_text"),
            example("c", reason="less_props", scope=BRAND),
        ]
    )
    assert pick(m).rules == Rules(copy_mode="none")
    assert not pick(m, "不要使用长期记忆").sources
    assert not pick(m, "标题用「原色」").sources
    assert not pick(m, name="粉底").sources
