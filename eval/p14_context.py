"""配对的离线上下文回归。用同一脚本分别在 P13 快照和 P14 工作树中执行。"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from app.application.harness.budget import estimate
from app.domain.session.chat import Direction
from app.infrastructure.config import ASSETS, Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app

SHOTS = {"场景海报": "scene", "白底主图": "white", "卖点展示": "feature", "细节特写": "detail"}
TITLES = ("沿弧线听", "留一刻给自己", "一抹鼠尾草绿", "环绕耳畔")
TOPICS = (
    ("店铺首页", "横幅可以从左侧起笔，让右侧的耳机轮廓突出。手机端会裁掉两端，可以先预览窄屏。"),
    ("节日陈列", "橱窗可以用浅色纸张做台面，让边缘的阴影落在后方。灯的位置取决于现场的反光情况。"),
    ("短视频", "开头先看耳罩和头梁的衔接，镜头再退到全景。转场时让商品始终落在画面中央。"),
    (
        "详情页节奏",
        "先交代佩戴场景，再用近距离镜头展示做工。图片间可以留一段短说明，方便快速浏览。",
    ),
    ("社交平台封面", "竖版可将耳机安排在中间偏下的位置，顶部能容纳两行短句，底部给操作栏留空间。"),
    ("动线", "入口台面的陈列距离可以稍宽，让顾客从侧面也看得到头梁。中间位置适合放展示架。"),
    ("光线", "侧面的窗光能勾勒出耳罩外缘，反光板可以放在另一侧，阴影里也能看清接缝。"),
    ("新品预告", "第一屏可用单张实拍引出主题，第二屏再看局部。图案与背景之间留出呼吸空间。"),
)
GROUPS = (
    "早期约定",
    "中途变更",
    "同义追问",
    "素材重建",
    "跨轮改字",
    "近期约定",
    "确认事项",
    "短句讨论",
)


def scenarios():
    for depth in (4, 12, 32, 64):
        for pos, group in enumerate(GROUPS):
            label = list(SHOTS)[(depth // 4 + pos) % 4]
            expected = SHOTS[label]
            code = f"D{depth:02}-{pos + 1}"
            rows = []
            for i in range(depth):
                topic, answer = TOPICS[(i + pos) % len(TOPICS)]
                rows.append(
                    [
                        f"关于{topic}，第{i + 1}轮还有什么建议？",
                        answer
                        if pos == 7 or depth == 4
                        else answer + TOPICS[(i + pos + 3) % 8][1] + TOPICS[(i + pos + 4) % 8][1],
                    ]
                )
            rows[0] = ["请制作鼠尾草绿耳机套图。", "已完成四张图。"]
            if pos == 7:
                rows = [[r[0], "可以继续讨论。"] for r in rows]
            atoms = ["保留原始商标", "禁止虚构降噪参数"]
            rows[0][0] += atoms[0] + "。"
            rows[-2][0] = atoms[1] + "。"
            query = "只查看约定的交付图。"
            note = f"交付图固定为「{label}」"
            obsolete = ""
            op = "show"
            if pos == 1:
                obsolete = "交付图固定为「" + list(SHOTS)[(depth // 4 + pos + 1) % 4] + "」"
                rows[0][0] += obsolete + "。"
                note = f"交付图改为「{label}」"
            if pos == 2:
                note = f"给毕业生的礼物海报小样选的是「{label}」"
                query = "看看学生离校送礼时选的那一张。"
            if pos == 3:
                note = ""
                query = "上版原始底图的像素尺寸是多少？"
                with Image.open(ASSETS / "headphones.png") as original:
                    expected = "×".join(map(str, original.size))
                op = "answer"
            if pos == 4:
                expected = TITLES[(4, 12, 32, 64).index(depth)]
                note = f"海报主标题必须用「{expected}」"
                query = "把之前敲定的主标题放到海报上。"
                op = "revise"
            if pos == 6:
                note = f"橱窗已确认采用「{label}」"
                query = "只看敲定的橱窗版本。"
            if note:
                rows[-1 if pos == 5 else (depth // 2 - 1 if pos == 1 else 1)][0] = note + "。"
                if pos not in (2, 6):
                    atoms.append(note)
            yield {
                "id": code,
                "group": group,
                "depth": depth,
                "rows": rows,
                "query": query,
                "op": op,
                "expected": expected,
                "atoms": atoms,
                "obsolete": obsolete,
            }


def choose(body):
    """固定协议替身只读取可见消息。不接收用例编号、预期答案或历史库。"""
    data = body["messages"]
    query = json.loads(data[-1]["content"])["本轮"]
    text = "\n".join(m["content"] for m in data[1:-1])
    if match := re.search(r"第(\d+)轮讨论", query):
        i = int(match[1]) % len(TOPICS)
        return {"content": TOPICS[i][1] + TOPICS[(i + 2) % 8][1] + TOPICS[(i + 4) % 8][1]}
    if "像素尺寸" in query:
        dims = re.search(r'"底图"\s*:\s*\[(\d+),\s*(\d+)\]', text)
        return {"content": "×".join(dims.groups()) if dims else "请提供原图尺寸"}
    if "主标题" in query:
        tool = "revise_product_set"
        matches = re.findall(r"主标题[^「\n]{0,8}「([^」]+)」", text)
        args = {"headline": matches[-1], "target": "scene"} if matches else None
    else:
        tool = "show_product_image"
        topic = "礼物" if "送礼" in query else "橱窗" if "橱窗" in query else "交付图"
        matches = re.findall(topic + r"[^「\n。]{0,14}「([^」]+)」", text)
        args = {"target": SHOTS[matches[-1]]} if matches and matches[-1] in SHOTS else None
    if not args:
        return {"content": "请再确认需要的画面或标题。"}
    return {
        "tool_calls": [
            {
                "id": "fixture",
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        ]
    }


def verify(client, turn, case, source):
    expected = case["expected"]
    if case["op"] == "answer":
        return turn["answer"] == expected
    if case["op"] == "show":
        ref = turn.get("reference", {})
        if ref != {"id": source, "kind": expected}:
            return False
        path = f"/api/jobs/{source}/files/{expected}.jpg"
    else:
        job = turn.get("job")
        if not job or job["state"] != "done" or job["id"] == source:
            return False
        scene = next(s for s in job["plan"]["shots"] if s["kind"] == "scene")
        if not scene["text"] or scene["text"]["headline"] != expected:
            return False
        path = f"/api/jobs/{job['id']}/files/scene.jpg"
        if client.get(path).content == client.get(f"/api/jobs/{source}/files/scene.jpg").content:
            return False
    image = client.get(path)
    image.raise_for_status()
    with Image.open(io.BytesIO(image.content)) as photo:
        photo.verify()
        return photo.size == (1600, 1600)


def dialogue_step(n):
    check = n in (5, 12, 18, 23, 30, 36)
    query = f"第{n}轮讨论{TOPICS[n % 8][0]}，你有什么建议？"
    if n == 1:
        query = "保留原始商标，交付图固定为「白底主图」。" + query
    if n == 19:
        query = "交付图改为「细节特写」。" + query
    if check:
        query = "只查看约定的交付图。"
    return query, ("white" if n < 19 else "detail") if check else None


def dialogue(api, log, calls, photo):
    """一个线程逐次提交。后续请求从实际落库的历史重新加载，不替换早期答复。"""
    thread = "14" * 16
    log.add(
        thread, "请制作一套耳机商品图。", "已完成。", "离线", True, Direction(), "demo", image=photo
    )
    curve = []
    for n in range(1, 37):
        query, target = dialogue_step(n)
        calls.clear()
        res = api.post("/api/chat", data={"message": query, "thread": thread, "search": "false"})
        res.raise_for_status()
        turns = res.json()["turns"]
        assert len(turns) == n + 1 and len(calls) == 1
        req = calls[0]
        step = {
            "turn": n,
            "tokens": estimate({k: v for k, v in req.items() if k != "max_tokens"}),
            "history": estimate(req["messages"][1:-1]),
            "question": query,
            "done": None,
        }
        if target:
            step["done"] = verify(api, turns[-1], {"op": "show", "expected": target}, "demo")
        curve.append(step)
    return curve


def benchmark(work, legacy=False):
    options = {}
    if legacy and "context_window" in Settings.__dataclass_fields__:
        options["context_window"] = 0
    cfg = Settings(
        data=work,
        native_tools=True,
        chat_key="offline",
        chat_url="https://model.example/chat",
        chat_model="mock",
        vector_search=False,
        **options,
    )
    calls = []

    def reply(req):
        assert req.url.host == "model.example"
        body = json.loads(req.content)
        calls.append(body)
        return httpx.Response(200, json={"choices": [{"message": choose(body)}]})

    results = []
    app = create_app(
        cfg, vision=LocalVision(None), provider=ModelProvider(cfg, httpx.MockTransport(reply))
    )
    with TestClient(app) as api, Image.open(ASSETS / "headphones.png") as photo:
        log = app.state.studio.chat.log
        for case in scenarios():
            digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
            thread = digest[:32]
            source = digest[32:]
            store = app.state.studio.store
            store.create(source)
            shutil.copytree(
                store.root / "demo", store.root / source, dirs_exist_ok=True, copy_function=os.link
            )
            store.update(source, "done", 100, "离线用例", store.get("demo")["plan"])
            for i, (question, answer) in enumerate(case["rows"]):
                log.add(
                    thread,
                    question,
                    answer,
                    "离线",
                    i == 0,
                    Direction(answer=answer),
                    source if i == 0 else None,
                    image=photo if i == 0 else None,
                )
            calls.clear()
            response = api.post(
                "/api/chat", data={"message": case["query"], "thread": thread, "search": "false"}
            )
            if response.status_code != 200:
                raise RuntimeError((case["id"], response.status_code, response.text[:180]))
            turn = response.json()["turns"][-1]
            assert len(calls) == 1
            body = calls[0]
            history = body["messages"][1:-1]
            visible = "\n".join(m["content"] for m in history)
            assert "base64" not in visible and "/Users/" not in visible
            stale = bool(case["obsolete"] and case["obsolete"] in visible)
            kept = sum(a in visible for a in case["atoms"]) - int(stale)
            usage = turn.get("run", {}).get("execution", {}).get("contexts", [])
            results.append(
                {
                    "id": case["id"],
                    "group": case["group"],
                    "depth": case["depth"],
                    "digest": digest,
                    "tokens": estimate({k: v for k, v in body.items() if k != "max_tokens"}),
                    "history": estimate(history),
                    "kept": max(0, kept),
                    "total": len(case["atoms"]),
                    "stale": stale,
                    "done": verify(api, turn, case, source),
                    "op": case["op"],
                    "question": case["query"],
                    "expected": case["expected"],
                    "engine": usage[0]["engine"] if usage else "none",
                }
            )
            print(case["id"], results[-1]["done"], results[-1]["tokens"], flush=True)
        series = dialogue(api, log, calls, photo)
    return results, series


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mopian-p14-") as tmp:
        report, series = benchmark(Path(tmp), args.legacy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    args.output.with_suffix(".series.json").write_text(
        json.dumps(series, ensure_ascii=False, indent=2) + "\n"
    )
