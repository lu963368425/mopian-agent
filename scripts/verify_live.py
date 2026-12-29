"""隔离验证示例商品。--local 仅在本机合成，--live 允许计费的外部服务。"""

import argparse
import io
import json
import time
import uuid
import zipfile
from dataclasses import replace
from datetime import datetime
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from PIL import Image

from app.domain.design.models import StudioError
from app.infrastructure.config import ASSETS, ROOT, QueueConfig, Settings
from app.infrastructure.llm.model_registry import ModelRegistry
from app.infrastructure.llm.provider import ModelProvider
from app.presentation.server import create_app

PROMPT = (
    "请为这款头戴式耳机做一套电商展示图。先看看其他品牌店铺是怎么拍的，"
    "从它们的展示图归纳构图、打光与文案写法，再用自然光影风格设计。"
    "海报标题用「听见松弛感」，卖点是柔和配色、弧形头梁。"
)
EXPECTED = ["search_products", "analyze_references", "create_product_set"]


def require(condition, message):
    if not condition:
        raise StudioError(message)


class MeasuredProvider(ModelProvider):
    """只记录调用次数、工具名与用量，走原始请求、地址校验和图片解码路径。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.chat_count = 0
        self.image_count = 0
        self.decisions = []
        self.tokens = []
        self.timings = []
        self.analyzed = False

    def choose_tool(self, system, history, current, tools):
        available = [item["function"]["name"] for item in tools]
        evidence = json.loads(current)["工具结果"]
        self.analyzed = any(
            e["tool"] == "analyze_references"
            and e["result"]["状态"] == "ready"
            and e["result"]["入选图数"] > 0
            for e in evidence
        )
        choice = super().choose_tool(system, history, current, tools)
        selected = choice[0] if isinstance(choice, tuple) else "answer"
        require(selected in [*available, "answer"], "模型选择了不可用工具。")
        record = {"available": available, "selected": selected}
        self.decisions.append(record)
        print("模型决策", record, flush=True)
        return choice

    def request(self, endpoint, key, payload, label):
        if endpoint == self.cfg.chat_url:
            require(self.chat_count < 3, "超过单次验证的对话请求限制。")
            self.chat_count += 1
        elif endpoint == self.cfg.image_url:
            require(self.analyzed and self.image_count == 0, "没有有效参考或已经请求过生图，停止。")
            self.image_count += 1
        else:
            raise StudioError("验证不允许额外的模型请求。")
        start = time.monotonic()
        try:
            body = super().request(endpoint, key, payload, label)
        finally:
            elapsed = round(time.monotonic() - start, 2)
            self.timings.append({"label": label, "seconds": elapsed})
        print(label, "请求完成", elapsed, "秒", flush=True)
        if endpoint == self.cfg.chat_url:
            count = (body.get("usage") or {}).get("total_tokens")
            self.tokens.append(count if isinstance(count, int) else None)
        elif body.get("data") and body["data"][0].get("url"):
            print("图片来源域名", urlsplit(body["data"][0]["url"]).hostname, flush=True)
        return body


def verify(client, provider, dest, *, local=False):
    with (ASSETS / "headphones.png").open("rb") as photo:
        response = client.post(
            "/api/runs",
            data={"message": PROMPT, "model_id": "local" if local else "auto"},
            files={"image": ("headphones.png", photo, "image/png")},
        )
    require(response.status_code == 202, "创建验证任务失败。")
    thread = response.json()
    run_id = thread["turns"][-1]["run"]["id"]
    stream = client.get(f"/api/runs/{run_id}/events")
    events = [
        json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")
    ]
    turn = client.get("/api/threads/" + thread["id"]).json()["turns"][-1]
    require(events and events == turn["run"]["events"], "事件回放与对话记录不一致。")
    results = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    (dest / "events.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for e in results:
        print(e["label"], e["status"], e["detail"], flush=True)
    require(events[-1]["type"] == "RUN_FINISHED", events[-1].get("detail") or "本轮失败。")
    job = turn["job"]
    require(job and job["state"] == "done", "没有得到成图。")
    plan = job["plan"]
    require(all(e["status"] == "done" for e in results), "存在未成功执行的步骤。")
    if local:
        require(
            [e["name"] for e in results] == ["inspect_product", "create_product_set"]
            and plan["brief"]["mode"] == "local"
            and plan["references"] is None
            and not (dest / "jobs" / job["id"] / "background.png").exists()
            and provider.chat_count == provider.image_count == 0,
            "本地模式应完全跳过联网服务。",
        )
        analysis = None
    else:
        analysis = verify_remote(provider, results, job, plan, dest)
    require(
        plan["shots"][0]["text"]["headline"] == "听见松弛感" and plan["shots"][1]["text"] is None,
        "未保留指定标题或白底图带文案。",
    )
    archive = client.get(f"/api/jobs/{job['id']}/download").raise_for_status().content
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        pictures = [n for n in z.namelist() if n.endswith(".jpg")]
        require(len(pictures) == 4 and z.testzip() is None, "导出套图不完整。")
        for name in pictures:
            with Image.open(io.BytesIO(z.read(name))) as image:
                image.load()
                require(
                    image.size == (1600, 1600) and image.format == "JPEG", "图片格式或尺寸不符。"
                )
        require(json.loads(z.read("设计方案.json")) == plan, "压缩包方案不一致。")
    (dest / "headphones.zip").write_bytes(archive)
    return {
        "steps": results,
        "analysis": analysis,
        "images": pictures,
        "job_id": job["id"],
    }


def verify_remote(provider, results, job, plan, dest):
    require(
        [d["selected"] for d in provider.decisions] == EXPECTED, "未完成预期的三次模型工具选择。"
    )
    require(
        set(provider.decisions[0]["available"]) == {"search_products", "create_product_set"},
        "首步未向模型同时提供搜索和制图选项。",
    )
    require(
        [e["name"] for e in results] == ["inspect_product", *EXPECTED],
        "未取得完整、成功的四步工具记录。",
    )
    study = plan["references"]
    require(
        study
        and study["status"] == "ready"
        and study["samples"]
        and study["composition"]
        and study["lighting"]
        and study["copy_type"],
        "缺少真实参考分析。",
    )
    require(
        plan["brief"]["mode"] == "model"
        and provider.image_count == 1
        and (dest / "jobs" / job["id"] / "background.png").is_file(),
        "未使用真实模型背景。",
    )
    return {
        "candidates": study["candidates"],
        "selected": len(study["samples"]),
        "sources": [s["store"] for s in study["samples"]],
        "composition": study["composition"],
        "lighting": study["lighting"],
        "copy": study["copy_type"],
        "visual_ranked": study["visual_ranked"],
        "ocr": study["ocr"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="允许真实的对话和生图请求，可能产生费用")
    mode.add_argument("--local", action="store_true", help="仅使用本地助手和本地背景")
    args = parser.parse_args()
    if args.local:
        cfg = Settings()
    else:
        cfg = ModelRegistry(Settings.load()).resolve("auto").settings
        require(
            cfg.chat_model and cfg.native_tools and cfg.enabled and cfg.shopping,
            "请先配置支持工具的对话模型、生图模型并开启检索。",
        )
        require(
            not cfg.with_vision and not cfg.markets.enabled_platforms(),
            "验证仅使用本机商品识别和品牌目录，请停用附加远程服务后再试。",
        )
    dest = ROOT / "runtime" / "verification" / uuid.uuid4().hex
    dest.mkdir(mode=0o700, parents=True)
    print("验证目录", dest, flush=True)
    # 验收脚本的计量适配器必须在同一进程中拦截请求。
    cfg = replace(
        cfg, data=dest, catalog=None, default_id="auto", use_legacy=False, queue=QueueConfig()
    )
    provider = MeasuredProvider(cfg)
    report = {
        "mode": "local" if args.local else "live",
        "started": datetime.now().astimezone().isoformat(),
        "prompt": PROMPT,
        "chat": cfg.chat_model,
        "image": cfg.image_model,
        "success": False,
    }
    try:
        with TestClient(create_app(cfg, provider=provider)) as client:
            report.update(verify(client, provider, dest, local=args.local))
        report["success"] = True
    except StudioError as exc:
        report["error"] = str(exc)
        raise
    finally:
        report.update(
            chat_calls=provider.chat_count,
            image_calls=provider.image_count,
            tokens=provider.tokens,
            requests=provider.timings,
            decisions=provider.decisions,
        )
        (dest / "verification.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("实际请求", provider.chat_count, "次对话", provider.image_count, "次生图", flush=True)
    print("验证通过，套图和记录已保存。")


if __name__ == "__main__":
    try:
        main()
    except StudioError as exc:
        raise SystemExit(str(exc)) from None
