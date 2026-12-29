"""按可信配置和响应 usage 计量。保留缺失值，绝不以预算上限充当实耗。"""

import json
import re
import tomllib
from datetime import timedelta, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

from app.domain.execution import ModelCall

BEIJING = timezone(timedelta(hours=8))
OPERATIONS = {
    "对话模型": "chat",
    "子 Agent 决策": "agent_decision",
    "商品文案创作": "copywriting",
    "文案商品取证": "copy_facts",
    "卖点多角度创作": "copy_angles",
    "文案独立评审": "copy_judge",
    "图文模型": "concept",
    "参考图分析": "reference",
    "开放品类识别": "category",
    "套图创意策划": "creative",
    "袋内颗粒定位": "particles",
    "纯空景复核": "screen",
    "成品一致性质检": "review",
    "背景模型": "image",
    "参考图生图": "edit",
}


def number(raw):
    return raw if type(raw) is int and 0 <= raw < 2**53 else None


def usage_of(raw):
    inp = number(raw.get("prompt_tokens", raw.get("input_tokens")))
    out = number(raw.get("completion_tokens", raw.get("output_tokens")))
    total = number(raw.get("total_tokens"))
    hit = number(raw.get("prompt_cache_hit_tokens"))
    details = raw.get("prompt_tokens_details", raw.get("input_tokens_details"))
    if hit is None and isinstance(details, dict):
        hit = number(details.get("cached_tokens"))
    if inp is None or (hit is not None and hit > inp):
        hit = None
    if inp is not None and out is not None:
        if total is None:
            total = inp + out
        elif total < inp + out:
            return {}
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": total, "cached_tokens": hit}


def price(value):
    if not re.fullmatch(r"\d{1,7}(?:\.\d{1,10})?", str(value)):
        raise ValueError("请检查 configs/pricing.toml 的非负单价")
    return Decimal(str(value))


class RateCard:
    def __init__(self, config):
        self.holidays = set(config.get("holidays", []))
        self.usd_cny = price(config.get("usd_cny", 0))
        self.rates = {}
        for row in config.get("rates", []):
            key = (row["host"].lower(), row["model"])
            rates = {k: price(v) for k, v in row.items() if k not in ("host", "model")}
            if key in self.rates or not (
                rates.keys() == {"per_request"}
                or {"input_million", "output_million"}
                <= rates.keys()
                <= {"input_million", "cached_million", "output_million", "offpeak_multiplier"}
            ):
                raise ValueError("请检查 configs/pricing.toml 的计价规则")
            self.rates[key] = rates

    def quote(self, host, model, call, when):
        rate = self.rates.get((host, model))
        if not rate or call.error:
            return
        if "per_request" in rate:
            call.rate = "request"
            call.cost_cny = str(rate["per_request"])
            return
        if call.input_tokens is None or call.output_tokens is None:
            return
        hit = call.cached_tokens or 0
        cost = (
            (call.input_tokens - hit) * rate["input_million"]
            + hit * rate.get("cached_million", rate["input_million"])
            + call.output_tokens * rate["output_million"]
        ) / 1_000_000
        call.rate = "tokens"
        if "offpeak_multiplier" in rate:
            t = when.astimezone(BEIJING)
            peak = (
                t.weekday() < 5
                and t.date().isoformat() not in self.holidays
                and (9 <= t.hour < 12 or 14 <= t.hour < 18)
            )
            call.rate = "peak" if peak else "offpeak"
            if not peak:
                cost *= rate["offpeak_multiplier"]
        if call.cached_tokens is None and "cached_million" in rate:
            call.rate += "_cache_unknown"
        call.cost_cny = format(cost, "f")


with (Path(__file__).resolve().parents[3] / "configs/pricing.toml").open("rb") as f:
    prices = RateCard(tomllib.load(f))


def identity(endpoint, payload):
    raw = payload.get("model")
    model = raw if isinstance(raw, str) and re.fullmatch(r"[\w./:-]{1,96}", raw) else "unknown"
    try:
        host = urlsplit(endpoint).hostname
    except ValueError:
        host = None
    return host, model


def publish(span, call: ModelCall):
    details = {}
    if call.business_code:
        span.set_attribute("mopian.business_code", call.business_code)
    if call.retry_after_seconds:
        span.set_attribute("mopian.retry_after_seconds", call.retry_after_seconds)
    for name, value in (("input", call.input_tokens), ("output", call.output_tokens)):
        if value is not None:
            span.set_attribute("gen_ai.usage." + name + "_tokens", value)
            details[name] = value
    if call.cached_tokens is not None:
        details["input"] -= call.cached_tokens
        details["cache_read_input_tokens"] = call.cached_tokens
    if call.total_tokens is not None:
        details["total"] = call.total_tokens
    if call.images and not call.error:
        details["images"] = call.images
    if details:
        span.set_attribute("langfuse.observation.usage_details", json.dumps(details))
    span.set_attribute("mopian.cost_known", call.cost_cny is not None)
    if call.cost_cny is not None:
        span.set_attribute("mopian.estimated_cny", call.cost_cny)
        span.set_attribute("langfuse.observation.metadata.estimated_cny", call.cost_cny)
        span.set_attribute("mopian.rate", call.rate)
        if prices.usd_cny:
            usd = Decimal(call.cost_cny) / prices.usd_cny
            span.set_attribute(
                "langfuse.observation.cost_details", json.dumps({"total": float(usd)})
            )
