"""只发送缩略图和固定指令。远端无法指定文件、工具、下载凭据或营销文案。"""

import base64
import io
import json
import time

from PIL import Image

from app.application.prompts.registry import prompt as render_prompt
from app.domain.catalog.discovery import SearchTerms
from app.domain.design.art import Frame, LayoutAdvice, Storyboard, VisionAttempt, VisualVerdict
from app.domain.design.models import ModelHTTPError, StudioError
from app.infrastructure.llm.model_connection import exchange
from app.infrastructure.llm.story_schema import ROLES, frame_for, integer, unwrap
from app.infrastructure.vision.local import decode


def thumbnail(image, limit):
    image = image.convert("RGBA")
    image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    white = Image.new("RGB", image.size, "white")
    white.paste(image, mask=image.getchannel("A"))
    buf = io.BytesIO()
    white.save(buf, "JPEG", quality=91)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def reference(folder, index, limit):
    with Image.open(folder / f"reference-{index - 1}.jpg") as image:
        return thumbnail(image, limit)


def temporary_busy(cfg, exc):
    return (
        cfg.reference_model.lower() == "glm-4.6v-flash"
        and cfg.reference_url.rstrip("/") == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        and exc.status == 429
        and exc.code in {"1302", "1305"}
        and exc.retry_after <= 12
    )


def wait_for_flash(seconds):
    """只统计服务明确拒收后的业务退避，额度锁等待由模型层另计。"""
    from app.application.harness import active
    from app.application.harness.trace import stage

    run = active.get()
    if run and time.monotonic() + seconds >= run.budget.deadline:
        raise StudioError("视觉服务冷却超出本轮剩余时间，不再重试。")
    with stage("vision.backoff") as span:
        start = time.monotonic()
        time.sleep(seconds)
        waited = round((time.monotonic() - start) * 1000)
        span.set_attribute("mopian.backoff_ms", waited)
        if run:
            run.flash_wait_ms += waited


def visual_request(provider, payload, label):
    """只重试官方 Flash 明确拒绝的短期限流。"""
    cfg = provider.cfg
    for n in range(3):
        try:
            return provider.request(cfg.reference_url, cfg.reference_key, payload, label)
        except ModelHTTPError as exc:
            if n == 2 or not temporary_busy(cfg, exc):
                raise
            wait_for_flash(max((3, 7)[n], exc.retry_after))


def analyze(
    provider, subject, folder, count, eligible=(), *, attempts=None, progress=None, context=""
):
    """只对官方 Flash 明确拒绝的短期限流退避。生图及状态未知的请求不重发。"""
    cfg = provider.cfg
    indices = list(range(1, count + 1))
    for n in range(3):
        attempt = VisionAttempt(references=indices)
        if attempts is not None:
            attempts.append(attempt)
        try:
            advice = _analyze_once(provider, subject, folder, indices, eligible, context)
        except ModelHTTPError as exc:
            attempt.result = f"HTTP {exc.status}" + (f" / {exc.code}" if exc.code else "")
            if n == 2 or not temporary_busy(cfg, exc):
                raise
            delay = max((2, 6)[n], exc.retry_after)
            # 缩小负载，使用本地已排序的优选参考。返回值重新映射到原始编号。
            indices = list(eligible[:2]) or indices[:2]
            if progress:
                progress(
                    39,
                    f"视觉服务暂忙（{exc.code}），等待 {delay:.1f} 秒后用 {len(indices)} 张参考图重试",
                )
            wait_for_flash(delay)
        except (StudioError, OSError) as exc:
            if isinstance(exc, OSError):
                attempt.result = "参考图读取失败"
            elif "版式" in str(exc):
                attempt.result = "返回版式无效"
            elif "超时" in str(exc):
                attempt.result = "视觉请求超时"
            else:
                attempt.result = "视觉请求或响应异常"
            raise
        else:
            attempt.result = "成功"
            return advice


def _structured(raw):
    if isinstance(raw, str):
        raw = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
    if not isinstance(raw, dict):
        raise TypeError
    return raw


def _story(raw):
    """严格隔离每一镜。丢弃越界页，保留其他已验证的构图，绝不接收自由文案。"""
    raw = unwrap(raw)
    roles = ROLES
    missing = []
    frames = {}
    for role in roles:
        value = frame_for(role, raw.get(role))
        if value is not None:
            frames[role] = value
        else:
            missing.append(role)
    if not frames:
        raise ValueError
    for role in missing:
        # 完整类型便于持久化。策划时以当轮检索到的知识库分镜替换占位页。
        frames[role] = Frame(setting="sunlit", anchor="right", focus="name")
    return Storyboard(
        family=raw.get("family", "general"),
        prop=raw.get("prop", "none"),
        recovered_roles=missing,
        **frames,
    )


def _layout(raw):
    data = _structured(raw).copy()
    story = data.pop("story", None)
    if story is None:
        story = data.pop("storyboard", None)
    if story is None and (set(data) & set(ROLES)):
        story = {k: data.pop(k) for k in (*ROLES, "family", "prop") if k in data}
    for key in ("reference", "height"):
        if key in data:
            data[key] = integer(data[key], key == "height")
    advice = LayoutAdvice.model_validate(data)
    try:
        advice.story = _story(story)
    except ValueError:
        pass
    return advice


def _analyze_once(provider, subject, folder, indices, eligible, context):
    cfg = provider.cfg
    urls = [thumbnail(subject, 640)] + [reference(folder, i, 384) for i in indices]
    instruction = render_prompt("reference", count=len(indices)) + render_prompt("story") + context
    if eligible:
        allowed = "、".join(str(i) for i, original in enumerate(indices, 1) if original in eligible)
        instruction += f"\n本轮通过版式筛选的参考编号为 {allowed}。reference 必须从这些编号中选取，构图与光色以选中的海报为准。其他图片仅作主体对照。食品外观仅以图0为准。"
    parts = [{"type": "text", "text": instruction}]
    parts.extend({"type": "image_url", "image_url": {"url": url}} for url in urls)
    payload = {"model": cfg.reference_model, "messages": [{"role": "user", "content": parts}]}
    if cfg.reference_model.lower().startswith("glm-"):
        payload["thinking"] = {"type": "disabled"}
    body = provider.request(cfg.reference_url, cfg.reference_key, payload, "参考图分析")
    try:
        raw = body["choices"][0]["message"]["content"]
        advice = _layout(raw)
        if advice.reference > len(indices):
            raise ValueError
        return advice.model_copy(update={"reference": indices[advice.reference - 1]})
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise StudioError("参考图分析没有给出有效版式。") from None


def plan_story(provider, subject, *, context="", rescue=False):
    """无合格参考图时，单用商品缩略图选择各张图的构图。"""
    cfg = provider.cfg
    content = [
        {
            "type": "text",
            "text": render_prompt("story") + context + "\n" + render_prompt("standalone"),
        },
        {"type": "image_url", "image_url": {"url": thumbnail(subject, 640)}},
    ]
    payload = {"model": cfg.reference_model, "messages": [{"role": "user", "content": content}]}
    if cfg.reference_model.lower().startswith("glm-"):
        payload["thinking"] = {"type": "disabled"}
    if rescue:
        data = provider.request(cfg.reference_url, cfg.reference_key, payload, "套图创意策划")
    else:
        data = visual_request(provider, payload, "套图创意策划")
    try:
        value = data["choices"][0]["message"]["content"]
        return _story(_structured(value))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        raise StudioError("套图策划结果格式无效。") from None


def discover_terms(provider, subject):
    """开放品类仅用主体缩略图，不转发用户指令、文件名、会话或 OCR 原文。"""
    cfg = provider.cfg
    instruction = render_prompt("category")
    content = [
        {"type": "text", "text": instruction},
        {"type": "image_url", "image_url": {"url": thumbnail(subject, 512)}},
    ]
    payload = {"model": cfg.reference_model, "messages": [{"role": "user", "content": content}]}
    if cfg.reference_model.lower().startswith("glm-"):
        payload["thinking"] = {"type": "disabled"}
    body = visual_request(provider, payload, "开放品类识别")
    try:
        raw = body["choices"][0]["message"]["content"]
        fields = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
        confidence = fields.pop("confidence", 0)
        if type(confidence) not in (float, int) or not 0.75 <= confidence <= 1:
            return None
        terms = SearchTerms.model_validate(fields)
        if terms.category.isascii() or not terms.english:
            return None
        return terms
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, RecursionError):
        return None


def screen_scene(provider, background):
    cfg = provider.cfg
    content = [
        {"type": "text", "text": render_prompt("empty_scene")},
        {"type": "image_url", "image_url": {"url": thumbnail(background, 896)}},
    ]
    payload = {"model": cfg.reference_model, "messages": [{"role": "user", "content": content}]}
    if cfg.reference_model.lower().startswith("glm-"):
        payload["thinking"] = {"type": "disabled"}
    # 仅官方 Flash 明确短期限流时允许一次退避，不能挤占成品复核额度。
    try:
        body = provider.request(cfg.reference_url, cfg.reference_key, payload, "纯空景复核")
    except ModelHTTPError as exc:
        from app.application.harness import active

        run = active.get()
        if not run or not temporary_busy(cfg, exc):
            raise
        stats = run.budget.report()
        if (
            stats["limits"].requests - stats["requests"] < 2
            or stats["limits"].tokens - stats["tokens"] < 12000
        ):
            raise
        wait_for_flash(max(4, exc.retry_after))
        body = provider.request(cfg.reference_url, cfg.reference_key, payload, "纯空景复核")
    try:
        result = _structured(body["choices"][0]["message"]["content"])
        if set(result) == {"scene"} and result["scene"] in ("empty", "reject"):
            return result["scene"]
    except (TypeError, ValueError, KeyError, IndexError, RecursionError):
        pass
    return "uncertain"


def review_set(provider, original, folder, shots):
    """对照原始底图与实际导出 JPEG，远端只能按固定枚举报错。"""
    cfg = provider.cfg
    titles = {s.kind.value: s.text.model_dump() if s.text else None for s in shots}
    instruction = render_prompt("review", titles=json.dumps(titles, ensure_ascii=False))
    content = [{"type": "text", "text": instruction}]
    content.append({"type": "image_url", "image_url": {"url": thumbnail(original, 704)}})
    for kind in ("scene", "white", "feature", "detail"):
        with Image.open(folder / f"{kind}.jpg") as image:
            content.append({"type": "image_url", "image_url": {"url": thumbnail(image, 544)}})
    payload = {"model": cfg.reference_model, "messages": [{"role": "user", "content": content}]}
    if cfg.reference_model.lower().startswith("glm-"):
        payload["thinking"] = {"type": "disabled"}
    body = visual_request(provider, payload, "成品一致性质检")
    try:
        raw = body["choices"][0]["message"]["content"]
        return VisualVerdict.model_validate_json(
            raw.strip().removeprefix("```json").removesuffix("```").strip()
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise StudioError("视觉模型未完整核验四张成品。") from None


def locate_particles(provider, subject, shape):
    """只接收稀疏前景点。所有几何、文字和像素判定留在本机。"""
    cfg = provider.cfg
    prompt = render_prompt("particles", shape=shape)
    parts = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": thumbnail(subject, 896)}},
    ]
    payload = {"model": cfg.reference_model, "messages": [{"role": "user", "content": parts}]}
    if cfg.reference_model.lower().startswith("glm-"):
        payload["thinking"] = {"type": "disabled"}
    body = provider.request(cfg.reference_url, cfg.reference_key, payload, "袋内颗粒定位")
    try:
        raw = body["choices"][0]["message"]["content"]
        result = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
        points = result["points"]
        if set(result) != {"points"} or not isinstance(points, list) or len(points) > 12:
            raise ValueError
        for pair in points:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(v) is not int or not 0 <= v < 1000 for v in pair)
            ):
                raise ValueError
        return list(dict.fromkeys(map(tuple, points)))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise StudioError("袋内颗粒定位结果无效。") from None


def edit_background(provider, folder, advice, prompt, secondary):
    cfg = provider.cfg
    with Image.open(folder / "cutout.png") as src:
        subject = thumbnail(src, 896)
    parts = [{"image": subject}]
    instruction = render_prompt("edit")
    if advice:
        parts.append({"image": reference(folder, advice.reference, 512)})
        instruction += "图二只参考布光和构图，不复刻图二商品。"
        if secondary is not None and secondary != advice.reference:
            parts.append({"image": reference(folder, secondary, 512)})
            instruction += "图三仅参考景深和光影，不复制其中的商品、道具或文字。"
    parts.append({"text": instruction + prompt})
    payload = {
        "model": cfg.edit_model,
        "input": {"messages": [{"role": "user", "content": parts}]},
        "parameters": {"n": 1, "size": "1024*1024", "prompt_extend": False},
    }
    body = provider.request(cfg.edit_url, cfg.edit_key, payload, "参考图生图")
    try:
        if "data" in body:
            raw = base64.b64decode(body["data"][0]["b64_json"], validate=True)
            return decode(raw, min_side=512).convert("RGB")
        content = body["output"]["choices"][0]["message"]["content"]
        url = next(item["image"] for item in content if isinstance(item.get("image"), str))
        raw = exchange(url, "场景下载", transport=provider.transport)
        return decode(raw, min_side=512).convert("RGB")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, StopIteration):
        raise StudioError("多图模型未返回有效场景。") from None
