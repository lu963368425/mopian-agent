"""同一组历史、两种上下文策略。默认只预演。--live 才访问 DeepSeek。"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import httpx
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from PIL import Image

from app.application.harness.meter import prices, usage_of
from app.domain.execution import ModelCall
from app.domain.session.chat import Direction
from app.infrastructure.config import ASSETS, ROOT, Settings
from app.infrastructure.llm.provider import ModelProvider
from app.infrastructure.vision.local import LocalVision
from app.presentation.server import create_app
from eval.p14_context import choose, dialogue_step, scenarios, verify
from eval.p14_report import BASELINE

MODEL = "deepseek-flash"
HOST = "api.deepseek.com"
URL = "https://" + HOST
ENDPOINT = URL + "/chat/completions"
OUTPUT = ROOT / "eval/runs/p14-live"
TZ = timezone(timedelta(hours=8))
BUDGET = Decimal(1)
THREAD = "14" * 16


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cases():
    """冻结历史，连续组只冻结用户输入。"""
    fixed = list(scenarios())
    frozen = json.loads(BASELINE.read_text())["cases"]
    for row, ref in zip(fixed, frozen, strict=True):
        if digest(row) != ref["digest"]:
            raise ValueError("与 P14 冻结题库不同")
        yield dict(row, digest=ref["digest"], suite="short" if row["depth"] == 4 else "long")
    for n in range(1, 37):
        query, target = dialogue_step(n)
        yield {
            "id": f"C{n:02}",
            "group": "交付检查" if target else "讨论",
            "depth": n,
            "digest": digest([n, query, target]),
            "query": query,
            "expected": target,
            "suite": "series",
            "op": "show" if target else "discuss",
        }


def balance(key):
    """不落盘余额，不跟随跳转，不提交对话或标识信息。"""
    with httpx.Client(timeout=12, trust_env=False, follow_redirects=False) as client:
        r = client.get(URL + "/user/balance", headers={"Authorization": "Bearer " + key})
        r.raise_for_status()
        [item] = [i for i in r.json()["balance_infos"] if i["currency"] == "CNY"]
        return Decimal(item["total_balance"])


def usage_row(reply, start):
    data = reply["usage"]
    fields = usage_of(data)
    if (
        any(
            type(data.get(k)) is not int
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        )
        or not fields
    ):
        raise ValueError("用量缺失")
    hit = fields["cached_tokens"]
    if (
        hit is None
        or fields["total_tokens"] != fields["input_tokens"] + fields["output_tokens"]
        or data.get("prompt_cache_miss_tokens", fields["input_tokens"] - hit)
        != fields["input_tokens"] - hit
    ):
        raise ValueError("用量拆分异常")
    quote = ModelCall(operation="chat", elapsed_ms=0, **fields)
    prices.quote(HOST, MODEL, quote, start)
    if not quote.cost_cny:
        raise ValueError("缺少单价")
    return {**fields, "cost": quote.cost_cny, "rate": quote.rate}


def dimensions(answer, expected):
    pairs = re.findall(r"(?<!\d)(\d+)\s*(?:像素|px)?\s*[×xX*乘]\s*(\d+)(?!\d)", answer)
    return {"×".join(p) for p in pairs} == {expected}


def visibility(case, messages):
    visible = "\n".join(m["content"] for m in messages[1:-1])
    if case["suite"] == "series":
        return {}
    stale = bool(case["obsolete"] and case["obsolete"] in visible)
    present = [a in visible for a in case["atoms"]]
    return {
        "kept": max(0, sum(present) - int(stale)),
        "total": len(present),
        "stale": stale,
        "present": present,
    }


class Ledger:
    def __init__(self, folder, live):
        self.folder = folder
        self.live = live
        self.calls = 0
        self.spent = Decimal(0)
        self.before = None

    def reserve(self, payload, row, when):
        # 用 UTF-8 字节数加协议余量预留输入，按未命中单价和完整输出上限预留费用。
        bound = ModelCall(
            operation="chat",
            elapsed_ms=0,
            input_tokens=len(json.dumps(payload, ensure_ascii=False).encode()) + 2048,
            output_tokens=payload["max_tokens"],
            cached_tokens=0,
        )
        prices.quote(HOST, MODEL, bound, when)
        if self.calls >= 136 or self.spent + Decimal(bound.cost_cny) > BUDGET:
            raise RuntimeError("达到测试预算")
        self.calls += 1
        row["seq"] = self.calls
        row["start"] = when.isoformat(timespec="seconds")
        if self.live:
            self.record("attempts", row)

    def record(self, name, row):
        with (self.folder / (name + ".jsonl")).open("a", encoding="utf-8") as f:
            print(json.dumps(row, ensure_ascii=False), file=f)


class Probe(ModelProvider):
    """只允许每题的唯一一次文本决策。额外模型调用在网络前拒绝。"""

    def __init__(self, cfg, ledger):
        super().__init__(cfg)
        self.ledger = ledger
        self.case = None
        self.row = {}

    def begin(self, case, arm):
        self.case = case
        self.row = {
            k: case[k] for k in ("suite", "id", "depth", "digest", "group", "op", "expected")
        }
        self.row["arm"] = arm

    def _send(self, endpoint, key, payload, label):
        case, self.case = self.case, None
        if (
            not case
            or endpoint != ENDPOINT
            or key != self.cfg.chat_key
            or label != "对话模型"
            or payload["model"] != MODEL
            or payload.get("thinking") != {"type": "disabled"}
            or not 0 < payload["max_tokens"] <= 2048
        ):
            raise RuntimeError("拒绝额外调用")
        messages = payload["messages"]
        wire = json.dumps(payload, ensure_ascii=False)
        if (
            not all(isinstance(m["content"], str) for m in messages)
            or any(s in wire for s in ("/Users/", "base64", "data:image", "file://", "sk-"))
            or json.loads(messages[-1]["content"])["本轮"] != case["query"]
        ):
            raise ValueError("只允许发送合成文本")
        payload = {**payload, "temperature": 0}
        row = self.row
        row.update(visibility(case, messages), request=digest(payload))
        start = datetime.now(TZ)
        self.ledger.reserve(payload, row, start)
        if not self.ledger.live:
            return {"choices": [{"message": choose(payload)}]}
        t = time.monotonic()
        try:
            body = super()._send(endpoint, key, payload, label)
            row.update(usage_row(body, start))
            self.ledger.spent += Decimal(row["cost"])
            choice = body["choices"][0]
            row.update(
                model=body["model"],
                receipt=digest(body["id"]),
                finish=choice.get("finish_reason"),
                tools=[x["function"]["name"] for x in choice["message"].get("tool_calls") or []],
            )
            if "flash" not in body["model"].lower():
                raise RuntimeError("返回的模型与预期不符")
            return body
        except Exception as exc:
            row.update(error=type(exc).__name__, status=getattr(exc, "status", None))
            raise
        finally:
            row["ms"] = round((time.monotonic() - t) * 1000)
            self.ledger.record("receipts", row)


def prepare(studio, photo, case):
    log = studio.chat.log
    if case["suite"] == "series":
        if case["depth"] == 1:
            log.add(
                THREAD,
                "请制作一套耳机商品图。",
                "已完成。",
                "离线",
                True,
                Direction(),
                "demo",
                image=photo,
            )
        return THREAD, "demo"
    thread, source = case["digest"][:32], case["digest"][32:]
    store = studio.store
    store.create(source)
    shutil.copytree(
        store.root / "demo", store.root / source, dirs_exist_ok=True, copy_function=os.link
    )
    store.update(source, "done", 100, "离线用例", store.get("demo")["plan"])
    for i, (q, a) in enumerate(case["rows"]):
        log.add(
            thread,
            q,
            a,
            "离线",
            i == 0,
            Direction(answer=a),
            source if i == 0 else None,
            image=photo if i == 0 else None,
        )
    return thread, source


def score(api, turn, case, source):
    if case["op"] == "discuss":
        return None, "讨论"
    if case["op"] == "answer":
        ok = dimensions(turn["answer"], case["expected"])
        return ok, "尺寸正确" if ok else "未答对尺寸"
    ok = verify(api, turn, case, source)
    if case["op"] == "revise":
        return ok, "已按标题改图" if ok else "未按标题改图"
    ref = turn.get("reference") or {}
    if not ref:
        return False, "未返回图片"
    return ok, ref.get("kind", "未知图片") if ref.get("id") == source else "其他作品"


def run_one(api, probe, arm, case, photo):
    thread, source = prepare(api.app.state.studio, photo, case)
    probe.begin(case, arm)
    res = api.post(
        "/api/chat", data={"message": case["query"], "thread": thread, "search": "false"}
    )
    row = probe.row
    if "seq" not in row or "error" in row:
        raise RuntimeError((case["id"], arm, res.status_code, row.get("error"), row.get("status")))
    if res.status_code != 200 or row.get("finish") == "length":
        row.update(
            done=False if case["op"] != "discuss" else None, actual="执行失败", http=res.status_code
        )
    else:
        turns = res.json()["turns"]
        turn = turns[-1]
        if case["suite"] == "series" and len(turns) != case["depth"] + 1:
            raise RuntimeError("对话未连续入库")
        contexts = turn.get("run", {}).get("execution", {}).get("contexts", [])
        done, actual = score(api, turn, case, source)
        row.update(
            done=done,
            actual=actual,
            engine=contexts[0]["engine"] if contexts else "none",
            http=res.status_code,
        )
    probe.ledger.record("results", row)
    print(
        row["seq"],
        arm,
        case["id"],
        row["done"],
        row.get("total_tokens", "dry"),
        row["actual"],
        flush=True,
    )
    if res.status_code != 200 and case["suite"] == "series":
        raise RuntimeError("连续对话中断")


def run(work, ledger):
    settings = dotenv_values(ROOT / ".env") if ledger.live else {}
    key = settings.get("STUDIO_DEEPSEEK_KEY") if ledger.live else "offline"
    if not key:
        raise ValueError("缺少 DeepSeek 密钥")
    batch = list(cases())
    with ExitStack() as stack:
        photo = stack.enter_context(Image.open(ASSETS / "headphones.png"))
        clients = {}
        for arm, window in (("p13", 0), ("p14", 12288)):
            cfg = Settings(
                data=work / arm,
                chat_model=MODEL,
                chat_url=ENDPOINT,
                chat_key=key,
                model_fake_ip=settings.get("STUDIO_MODEL_FAKE_IP") == "1",
                native_tools=True,
                vector_search=False,
                context_window=window,
                chat_thinking=False,
            )
            probe = Probe(cfg, ledger)
            app = create_app(cfg, vision=LocalVision(None), provider=probe)
            api = stack.enter_context(TestClient(app, raise_server_exceptions=False))
            if app.state.studio.provider_for(app.state.studio.registry.defaults) is not probe:
                raise RuntimeError("配置未隔离")
            clients[arm] = api, probe
        if ledger.live:
            ledger.before = balance(key)
        try:
            for i, case in enumerate(batch):
                for arm in ("p13", "p14") if i % 2 == 0 else ("p14", "p13"):
                    run_one(*clients[arm], arm, case, photo)
        finally:
            if ledger.live and ledger.calls:
                time.sleep(4)
                delta = None
                try:
                    delta = str(ledger.before - balance(key))
                except (ValueError, httpx.HTTPError, KeyError):
                    print("无法读取结算差额")
                ledger.record(
                    "check", {"calls": ledger.calls, "estimate": str(ledger.spent), "delta": delta}
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--out", type=Path, default=OUTPUT)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="mopian-flash-") as folder:
        work = Path(folder)
        dest = args.out if args.live else work / "dry"
        dest.mkdir(exist_ok=False, parents=True)
        ledger = Ledger(dest, args.live)
        run(work, ledger)
        print("live" if args.live else "dry", ledger.calls, "完成")


if __name__ == "__main__":
    main()
