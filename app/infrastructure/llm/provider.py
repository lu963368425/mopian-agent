"""可选的模型适配器。端点只取自服务端配置，同时支持 Base64 和受限的 HTTPS 图片链接。"""

import base64
import hashlib
import io
import json
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from urllib.parse import urlsplit

from PIL import Image

from app.application.context import SessionContext
from app.application.harness import execution
from app.application.harness.meter import OPERATIONS, identity, prices, publish, usage_of
from app.application.harness.trace import error_kind, measured, stage
from app.application.prompts.registry import prompt as render_prompt
from app.domain.design.models import (
    Brief,
    Concept,
    CopyFormatError,
    ModelHTTPError,
    StudioError,
    Style,
)
from app.domain.execution import ModelCall
from app.domain.session.chat import Direction, MissingDecision, ToolBatch
from app.infrastructure.config import Settings
from app.infrastructure.llm.flash_gate import flash_slot
from app.infrastructure.llm.model_connection import exchange
from app.infrastructure.queue.task_state import guard_external
from app.infrastructure.vision.local import decode

SCENES = {
    Style.GARDEN: "a light sage plaster wall, leafy dappled shadows, cream limestone table",
    Style.WARM: "sunlit sand beige studio, arched shadows, matte ivory plinth surface",
    Style.COOL: "ice blue seamless cyclorama, soft blue shadows and cool diffused skylight",
}


class ModelProvider:
    def __init__(self, settings: Settings, transport=None):
        self.cfg = settings
        self.transport = transport

    def request(self, endpoint, key, payload, label):
        payload = dict(payload)
        operation = OPERATIONS.get(label, "request")
        host, model = identity(endpoint, payload)
        serialize = (
            self.transport is None
            and getattr(self.cfg, "data", None) is not None
            and host == "open.bigmodel.cn"
            and model.lower() == "glm-4.6v-flash"
        )
        with (
            execution(self.cfg) as run,
            stage("model." + operation) as span,
            run.supervisor.authorize(operation),
            flash_slot(self.cfg.data, run.budget) if serialize else nullcontext(0) as gate_ms,
            run.budget.reserve(payload, service=(host, model)) as usage,
        ):
            span.set_attribute("mopian.agent", run.budget.actor)
            span.set_attribute("mopian.gate_ms", gate_ms)
            cp = run.checkpoints
            if cp:
                slot, saved = cp.begin_call(endpoint, payload, label)
                if saved is not None:
                    span.set_attribute("mopian.reused", True)
                    body = saved["body"]
                    if isinstance(body.get("usage"), dict):
                        usage.update(usage_of(body["usage"]))
                    run.budget.record(ModelCall.model_validate(saved["call"]))
                    return body
            # 被治理层拦截的请求只保留错误步骤，不计入 Langfuse 的 generation。
            span.set_attribute("langfuse.observation.type", "generation")
            span.set_attribute("gen_ai.request.model", model)
            span.set_attribute("langfuse.observation.model.name", model)
            span.set_attribute(
                "gen_ai.operation.name", "chat" if "messages" in payload else "image_generation"
            )
            started = time.monotonic()
            when = datetime.now(UTC)
            status = None
            code = ""
            retry_after = 0
            error = ""
            try:
                if not cp:
                    guard_external()
                body = self._send(endpoint, key, payload, label)
                if not isinstance(body, dict) or body.get("error"):
                    raise StudioError("模型服务未返回有效结果，请检查服务状态。")
                if isinstance(body.get("usage"), dict):
                    usage.update(usage_of(body["usage"]))
                if cp and label in {"背景模型", "参考图生图"}:
                    body = self._persistable_image(body, label)
                return body
            except BaseException as exc:
                error = error_kind(exc)
                status = getattr(exc, "status", None)
                if isinstance(exc, ModelHTTPError):
                    code = exc.code
                    retry_after = exc.retry_after
                raise
            finally:
                count = payload.get("n", payload.get("parameters", {}).get("n", 1))
                call = ModelCall(
                    operation=operation,
                    gate_ms=gate_ms,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                    images=count if "messages" not in payload else 0,
                    error=error,
                    http_status=status if type(status) is int else None,
                    business_code=code,
                    retry_after_seconds=retry_after,
                    **usage,
                )
                prices.quote(host, model, call, when)
                run.budget.record(call)
                publish(span, call)
                if cp and not error:
                    cp.complete_call(slot, body, call)

    def _persistable_image(self, body, label):
        """优先缓存图片字节，避免把带签名的临时链接写入断点。"""
        try:
            if label == "背景模型":
                item = body["data"][0]
                if item.get("b64_json"):
                    encoded = item["b64_json"]
                else:
                    data = exchange(
                        item["url"],
                        "生成图片下载",
                        transport=self.transport,
                        model_fake_ip=self.cfg.model_fake_ip
                        and urlsplit(self.cfg.image_url).hostname == "open.bigmodel.cn",
                    )
                    encoded = base64.b64encode(data).decode()
            else:
                content = body["output"]["choices"][0]["message"]["content"]
                url = next(item["image"] for item in content if isinstance(item.get("image"), str))
                encoded = base64.b64encode(
                    exchange(url, "场景下载", transport=self.transport)
                ).decode()
            return {"data": [{"b64_json": encoded}], "usage": body.get("usage")}
        except (KeyError, TypeError, AttributeError, IndexError, StopIteration):
            raise StudioError("生图模型未返回可保存的图片。") from None

    def _send(self, endpoint, key, payload, label):
        raw = exchange(
            endpoint,
            label,
            key=key,
            payload=payload,
            transport=self.transport,
            model_fake_ip=self.cfg.model_fake_ip,
        )
        if len(key) >= 8 and key.encode() in raw:
            raise StudioError(f"{label}响应包含凭据，已拒绝处理。")
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            raise StudioError(f"{label}返回格式异常，请稍后重试。") from None

    @property
    def can_analyze_art(self):
        return bool(self.cfg.reference_model and self.cfg.reference_url)

    @measured("provider.reference")
    def analyze_art(
        self, subject, folder, count, *, eligible=(), attempts=None, progress=None, context=""
    ):
        from app.infrastructure.llm.art_provider import analyze

        return analyze(
            self,
            subject,
            folder,
            count,
            eligible,
            attempts=attempts,
            progress=progress,
            context=context,
        )

    @measured("provider.category")
    def discover_terms(self, subject):
        from app.infrastructure.llm.art_provider import discover_terms

        return discover_terms(self, subject)

    @measured("provider.plan_story")
    def plan_story(self, subject, *, context=""):
        from app.infrastructure.llm.art_provider import plan_story

        return plan_story(self, subject, context=context)

    @measured("provider.recover_story")
    def recover_story(self, subject, *, context=""):
        from app.infrastructure.llm.art_provider import plan_story

        return plan_story(self, subject, context=context, rescue=True)

    @measured("provider.screen")
    def screen_scene(self, background):
        from app.infrastructure.llm.art_provider import screen_scene

        return screen_scene(self, background)

    @measured("provider.review_set")
    def review_set(self, original, folder, shots):
        from app.infrastructure.llm.art_provider import review_set

        return review_set(self, original, folder, shots)

    @measured("provider.particles")
    def locate_particles(self, subject, shape):
        from app.infrastructure.llm.art_provider import locate_particles

        return locate_particles(self, subject, shape)

    @property
    def can_edit_scene(self):
        return bool(self.cfg.edit_model and self.cfg.edit_url)

    @property
    def can_edit_subject(self):
        # 显式选择编辑模型时可只用底图。旧版多连接在无参考时仍用文生图。
        return self.can_edit_scene and not self.cfg.enabled

    @property
    def can_edit_feature(self):
        return self.can_edit_scene and self.cfg.edit_feature

    @measured("provider.edit_scene")
    def edit_scene(self, folder, advice, prompt, secondary=None):
        from app.infrastructure.llm.art_provider import edit_background

        return edit_background(self, folder, advice, prompt, secondary)

    @property
    def can_judge_ads(self):
        cfg = self.cfg
        return bool(
            cfg.copy_judge
            and cfg.copy_vision
            and cfg.reference_url
            and cfg.reference_model
            and cfg.chat_url
            and cfg.chat_model
            and cfg.reference_model.casefold() != cfg.chat_model.casefold()
        )

    @property
    def can_plan_ads(self):
        cfg = self.cfg
        return bool(
            getattr(cfg, "copy_p8", False)
            and self.can_judge_ads
            and urlsplit(cfg.chat_url).hostname == "api.deepseek.com"
            and cfg.chat_model.lower().startswith("deepseek")
        )

    @measured("provider.observe_ads")
    def observe_ads(self, subject, facts):
        from app.infrastructure.llm.ad_response import decode
        from app.infrastructure.llm.art_provider import thumbnail

        if not self.can_plan_ads:
            raise StudioError("未配置商品取证")
        cfg = self.cfg
        prompt = render_prompt("ad_observe", facts=json.dumps(facts, ensure_ascii=False))
        parts = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": thumbnail(subject, 512)}},
        ]
        payload = {
            "model": cfg.reference_model,
            "max_tokens": 320,
            "messages": [{"role": "user", "content": parts}],
        }
        if cfg.reference_model.lower().startswith("glm-"):
            payload["thinking"] = {"type": "disabled"}
        try:
            body = self.request(cfg.reference_url, cfg.reference_key, payload, "文案商品取证")
        except ModelHTTPError as exc:
            from app.application.harness import active
            from app.infrastructure.llm.art_provider import temporary_busy, wait_for_flash

            run = active.get()
            # 只对明确拒收的短期限流额外尝试一次，预留创作、评审、生图与质检。
            if (
                not run
                or not temporary_busy(cfg, exc)
                or run.budget.limits.requests - run.budget.requests < 6
            ):
                raise
            wait_for_flash(max(2, exc.retry_after))
            body = self.request(cfg.reference_url, cfg.reference_key, payload, "文案商品取证")
        return decode(body, "seen")

    def _ad_text(self, prompt, label, tokens, temperature):
        if not self.can_plan_ads:
            raise StudioError("未配置文案创作与评审")
        cfg = self.cfg
        # 每次只发送一条新消息，审稿请求没有撰稿会话、作者或排序信息。
        payload = {
            "model": cfg.chat_model,
            "max_tokens": tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": prompt}],
        }
        return self.request(cfg.chat_url, cfg.chat_key, payload, label)

    @measured("provider.write_angles")
    def write_angles(self, data):
        from app.infrastructure.llm.ad_response import clean_drafts

        prompt = render_prompt("ad_angles", brief=json.dumps(data, ensure_ascii=False))
        return clean_drafts(self._ad_text(prompt, "卖点多角度创作", 720, 0.65))

    @measured("provider.blind_review")
    def blind_review(self, ballot):
        from app.infrastructure.llm.ad_response import decode

        prompt = render_prompt("ad_blind", ballot=json.dumps(ballot, ensure_ascii=False))
        return decode(self._ad_text(prompt, "文案独立评审", 1152, 0.0), "scores")

    @measured("provider.judge_ads")
    def judge_ads(self, ballot):
        if not self.can_judge_ads:
            raise StudioError("未配置独立审稿模型")
        cfg = self.cfg
        prompt = render_prompt("ad_judge", ballot=json.dumps(ballot, ensure_ascii=False))
        payload = {
            "model": cfg.chat_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 900,
        }
        if urlsplit(cfg.chat_url).hostname == "api.deepseek.com":
            payload["thinking"] = {"type": "disabled"}
            payload["response_format"] = {"type": "json_object"}
        result = self.request(cfg.chat_url, cfg.chat_key, payload, "文案独立评审")
        try:
            raw = result["choices"][0]["message"]["content"]
            if not isinstance(raw, str) or len(raw) > 8192:
                raise ValueError
            return json.loads(raw)
        except (ValueError, TypeError, KeyError, IndexError, RecursionError):
            raise StudioError("文案评审格式无效") from None

    @measured("provider.write_ads")
    def write_ads(self, subject, context):
        """单次视觉创作，使用已选参考模型、统一预算和可恢复的调用记录。"""
        from app.infrastructure.llm.art_provider import _structured, thumbnail

        cfg = self.cfg
        if not (cfg.copy_vision and cfg.reference_url and cfg.reference_model):
            return []
        focused = bool(self.can_judge_ads and context.get("核实词组"))
        text = render_prompt(
            "ad_feature" if focused else "ad_copy", context=json.dumps(context, ensure_ascii=False)
        )
        parts = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": thumbnail(subject, 512)}},
        ]
        payload = {
            "model": cfg.reference_model,
            "max_tokens": 750,
            "messages": [{"role": "user", "content": parts}],
        }
        if cfg.reference_model.lower().startswith("glm-"):
            payload["thinking"] = {"type": "disabled"}
        body = self.request(cfg.reference_url, cfg.reference_key, payload, "商品文案创作")
        try:
            result = _structured(body["choices"][0]["message"]["content"])
            drafts = result["drafts"]
            if not isinstance(drafts, list) or len(drafts) > 3:
                raise ValueError
            return [
                {"feature": row["feature"]} if focused else row
                for row in drafts
                if isinstance(row, dict)
                and (
                    isinstance(row.get("feature"), str) and len(row["feature"]) <= 54
                    if focused
                    else set(row) == {"scene", "feature", "detail"}
                    and all(isinstance(v, str) and len(v) <= 32 for v in row.values())
                )
            ]
        except (ValueError, IndexError, KeyError, TypeError, AttributeError, RecursionError):
            raise CopyFormatError("视觉文案未返回有效候选。") from None

    @measured("provider.concept")
    def concept(self, image: Image.Image, brief: Brief) -> Concept:
        thumb = image.convert("RGB")
        thumb.thumbnail((768, 768))
        buffer = io.BytesIO()
        thumb.save(buffer, "JPEG", quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        prompt = render_prompt("concept", brief=brief.model_dump_json())
        payload = {
            "model": self.cfg.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
        }
        body = self.request(self.cfg.vision_url, self.cfg.vision_key, payload, "图文模型")
        try:
            value = body["choices"][0]["message"]["content"]
            return Concept.model_validate_json(
                value.strip().removeprefix("```json").removesuffix("```").strip()
            )
        except (AttributeError, ValueError, KeyError, IndexError, TypeError):
            raise StudioError("图文模型未返回所需的商品和文案字段。") from None

    @measured("provider.generate_scene")
    def generate_scene(
        self,
        style: Style,
        category: str,
        scene_prompt: str = "",
        composition: str = "",
        *,
        stage: str = "",
    ):
        prompt = (
            render_prompt("image", stage=stage)
            if stage
            else render_prompt(
                "default_scene",
                scene=scene_prompt or SCENES[style],
                composition=composition
                or "Keep center right empty for later compositing, upper left quiet for copy.",
            )
        )
        payload = {"model": self.cfg.image_model, "prompt": prompt, "n": 1, "size": "1024x1024"}
        if self.cfg.image_model.lower() == "glm-image":
            payload.pop("n")
            payload["size"] = "1280x1280"
            # 只向已确认开通该权限的智谱官方接口申请原生无水印输出。
            if (
                self.cfg.glm_watermark_free
                and self.cfg.image_url.rstrip("/")
                == "https://open.bigmodel.cn/api/paas/v4/images/generations"
            ):
                payload["watermark_enabled"] = False
        body = self.request(self.cfg.image_url, self.cfg.image_key, payload, "背景模型")
        try:
            item = body["data"][0]
            if item.get("b64_json"):
                data = base64.b64decode(item["b64_json"], validate=True)
            elif isinstance(item.get("url"), str):
                data = exchange(
                    item["url"],
                    "生成图片下载",
                    transport=self.transport,
                    model_fake_ip=self.cfg.model_fake_ip
                    and urlsplit(self.cfg.image_url).hostname == "open.bigmodel.cn",
                )
            else:
                raise ValueError
            scene = decode(data, min_side=512).convert("RGB")
            # 诊断信息随单张图片传递，避免并发任务共享状态。只保存摘要，不留临时 URL。
            scene.info["response_sha256"] = hashlib.sha256(data).hexdigest()
            scene.info["watermark_enabled"] = payload.get("watermark_enabled")
            return scene
        except (AttributeError, ValueError, KeyError, IndexError, TypeError):
            raise StudioError(
                "背景模型需返回 data[0].b64_json 或 data[0].url 格式的有效图片。"
            ) from None

    def role_action(self, system, brief, tools):
        """Single bounded tool choice. The role never receives the chat history or image bytes."""
        cfg = self.cfg
        payload = {
            "model": cfg.chat_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": brief}],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 256,
        }
        if urlsplit(cfg.chat_url).hostname == "api.deepseek.com" and cfg.chat_thinking is not None:
            payload["thinking"] = {"type": "disabled"}
        return self.parse_decision(
            self.request(cfg.chat_url, cfg.chat_key, payload, "子 Agent 决策")
        )

    def _chat(self, payload, history):
        cfg = self.cfg
        with execution(cfg) as run:
            if isinstance(history, SessionContext):
                history.assemble(payload, run)
            else:
                payload["messages"][1:1] = history
            return self.request(cfg.chat_url, cfg.chat_key, payload, "对话模型")

    @measured("provider.tool_decision")
    def choose_tool(self, system, history, current, tools):
        payload = {
            "model": self.cfg.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": current},
            ],
        }
        if (
            self.cfg.chat_thinking is not None
            and urlsplit(self.cfg.chat_url).hostname == "api.deepseek.com"
        ):
            payload["thinking"] = {"type": "enabled" if self.cfg.chat_thinking else "disabled"}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        return self.parse_decision(self._chat(payload, history))

    @staticmethod
    def parse_decision(body):
        """只解码协议。整批工具的权限和参数在执行任何一个之前统一校验。"""
        try:
            if body.get("error"):
                raise StudioError("对话模型返回服务错误，本轮已停止。")
            choice = body["choices"][0]
            message = choice["message"]
            finish = choice.get("finish_reason")
            content = message.get("content")
            refused = isinstance(content, list) and any(
                block.get("type") == "refusal" for block in content
            )
            if message.get("refusal") or refused or finish == "content_filter":
                raise StudioError("对话模型未接受本次请求，本轮已停止。")
            if finish not in (None, "stop", "tool_calls", "function_call", "length"):
                raise StudioError("对话模型异常中止，本轮已停止。")
            calls = message.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                raise TypeError
            if calls and message.get("function_call"):
                raise TypeError
            if not calls and message.get("function_call"):
                calls = [{"type": "function", "function": message["function_call"]}]
            if finish == "length":
                if calls:
                    raise StudioError("模型返回的工具调用被截断，本批操作未执行。")
                raise MissingDecision("对话模型的回复被截断，请精简需求后重试。")
            if calls:
                if len(calls) > 3:
                    raise StudioError("模型返回了不支持的工具组合，本批操作未执行。")
                parsed = []
                for call in calls:
                    if call["type"] != "function":
                        raise StudioError("模型请求的工具类型不受支持。")
                    fn = call["function"]
                    raw = fn["arguments"]
                    args = json.loads(raw) if isinstance(raw, str) else raw
                    if not isinstance(args, dict) or not isinstance(fn["name"], str):
                        raise TypeError
                    parsed.append((fn["name"], args))
                return parsed[0] if len(parsed) == 1 else ToolBatch(tuple(parsed))
            if finish in ("tool_calls", "function_call") or "content" not in message:
                raise TypeError
            if isinstance(content, list):
                if any(block.get("type") != "text" for block in content):
                    raise TypeError
                content = "\n".join(block["text"] for block in content)
            if content is None or isinstance(content, str) and not content.strip():
                raise MissingDecision("对话模型返回了空回复，请重试或选择本地助手。")
            return Direction(answer=content)
        except json.JSONDecodeError:
            raise StudioError("对话模型返回的工具参数不是有效的 JSON，本批操作未执行。") from None
        except (AttributeError, ValueError, KeyError, IndexError, TypeError, RecursionError):
            raise StudioError("对话模型返回的消息格式异常，本批操作未执行。") from None

    @measured("provider.direction")
    def direct(self, text, history, product, attached, observations=None):

        system = render_prompt("direction")
        current = json.dumps(
            {"本轮": text, "有新图": attached, "上次商品": product, "底图摘要": observations or []},
            ensure_ascii=False,
        )
        payload = {
            "model": self.cfg.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": current},
            ],
        }
        body = self._chat(payload, history)
        try:
            raw = body["choices"][0]["message"]["content"]
            value = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            if not isinstance(value, dict) or not value.get("action"):
                raise ValueError
            decision = Direction.model_validate(value)
            if decision.action == "answer" and not decision.answer:
                raise ValueError
            return decision
        except (AttributeError, ValueError, KeyError, IndexError, TypeError, RecursionError):
            raise StudioError("对话模型没有返回有效的创作指令。请重试或选择本地助手。") from None
