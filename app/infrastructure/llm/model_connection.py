"""模型网络出口。地址校验与实际请求使用同一次 DNS 解析的结果。"""

import ipaddress
import json
import socket
import time
from email.utils import parsedate_to_datetime

import httpx

from app.application.harness.trace import stage
from app.domain.design.models import ModelHTTPError, StudioError

ROUTES = {"chat": "/chat/completions", "image": "/images/generations"}
LOCAL = {"localhost", "127.0.0.1", "::1"}
# 仅对本地代理常用的虚拟 DNS 网段开放指定 HTTPS 主机，私网及混合解析继续拒绝。
PROXY_IPS = ipaddress.ip_network("198.18.0.0/16")
MODEL_HOSTS = {"api.deepseek.com", "open.bigmodel.cn"}
IMAGE_HOSTS = {"maas-watermark-prod-new.cn-wlcb.ufileos.com"}


def parse_url(value: str, *, download=False) -> httpx.URL:
    try:
        if not value or "\\" in value or any(c.isspace() for c in value):
            raise ValueError
        url = httpx.URL(value)
        if (
            not url.host
            or url.userinfo
            or url.fragment
            or url.port == 0
            or ("?" in value and not download)
            or "#" in value
        ):
            raise ValueError
        if url.scheme != "https" and not (
            not download and url.scheme == "http" and url.host in LOCAL
        ):
            raise ValueError
        if url.host in LOCAL and not download:
            return url
        try:
            address = ipaddress.ip_address(url.host)
        except ValueError:
            return url
        if not public_ip(address):
            raise ValueError
        return url
    except (ValueError, httpx.InvalidURL, UnicodeError):
        if download:
            raise StudioError("生图服务需返回公网 HTTPS 图片链接或 Base64 图片。") from None
        raise StudioError(
            "请填写 HTTPS 接口地址，不含用户名、密码、查询参数或片段。本机网关可使用 http://127.0.0.1。"
        ) from None


def endpoint(kind: str, raw: str) -> str:
    url = str(parse_url(raw)).rstrip("/")
    route = ROUTES[kind]
    if url.endswith(route):
        return url
    if url.endswith(tuple(ROUTES.values())):
        raise StudioError("接口类型不匹配，请检查对话和生图的地址。")
    return url + route


def public_ip(address):
    if isinstance(address, ipaddress.IPv6Address):
        address = address.ipv4_mapped or address
    return (
        address.is_global
        and not address.is_multicast
        and not address.is_reserved
        and not address.is_loopback
    )


def destination(url: httpx.URL, *, download: bool, model_fake_ip: bool = False):
    host = url.host
    if host in LOCAL and not download:
        address = "127.0.0.1" if host == "localhost" else host
    else:
        try:
            answers = socket.getaddrinfo(host, url.port or 443, type=socket.SOCK_STREAM)
            ips = list(dict.fromkeys(ipaddress.ip_address(a[4][0]) for a in answers))
        except (ValueError, UnicodeError, OSError):
            raise StudioError("无法解析模型或图片服务地址，请检查域名和网络。") from None
        proxy = (
            model_fake_ip
            and url.scheme == "https"
            and url.port is None
            and host in (IMAGE_HOSTS if download else MODEL_HOSTS)
            and all(ip in PROXY_IPS for ip in ips)
        )
        if not ips or not (proxy or all(public_ip(ip) for ip in ips)):
            raise StudioError("模型和图片服务必须使用公网地址，模型接口也可以指定本机网关。")
        address = str(next((a for a in ips if a.version == 4), ips[0]))
    return url.copy_with(host=address)


def exchange(value, label, *, key="", payload=None, transport=None, model_fake_ip=False):
    # 图片地址来自供应商，始终使用独立的无凭据 GET，禁止重定向。
    download = payload is None
    url = parse_url(value, download=download)
    pinned = (
        destination(url, download=download, model_fake_ip=model_fake_ip)
        if transport is None
        else url
    )
    # 临时下载链路可单独重试一次，不重放任何可能计费的模型 POST。
    if not download:
        return _send(url, pinned, label, key, payload, transport)
    try:
        with stage("image.download", attempt=1):
            return _send(url, pinned, label, key, payload, transport)
    except TemporaryDownloadError:
        time.sleep(0.6)
        with stage("image.download", attempt=2):
            return _send(url, pinned, label, key, payload, transport)


class TemporaryDownloadError(StudioError):
    """已完成生图，但取图时上游或网络短暂异常。"""


class ModelTimeout(StudioError):
    category = "timeout"


def _retry_after(value):
    if not value:
        return 0
    try:
        if value.isascii() and value.isdigit():
            return min(int(value), 2**31 - 1)
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return 0


def _business_code(response):
    # 只取智谱四位业务码。错误正文可能含凭据、链接及用户原文。
    try:
        data = bytearray()
        for chunk in response.iter_bytes(chunk_size=4096):
            if len(data) + len(chunk) > 16384:
                return ""
            data.extend(chunk)
        obj = json.loads(data)
        if not isinstance(obj, dict):
            return ""
        error = obj.get("error")
        code = str(
            error.get("code") if isinstance(error, dict) and "code" in error else obj.get("code")
        )
        if len(code) == 4 and code.isascii() and code.isdigit():
            return code
    except (ValueError, KeyError, TypeError, RecursionError, httpx.HTTPError):
        pass
    return ""


def _send(url, pinned, label, key, payload, transport):
    download = payload is None
    headers = {"Host": url.netloc.decode("ascii")}
    if key and not download:
        headers["Authorization"] = "Bearer " + key
    limit = (16 if download else 32) * 1024 * 1024
    # 场景生成是同步接口。服务排队可能超过普通对话的等待时间。
    image_generation = not download and url.path.rstrip("/").endswith(
        (ROUTES["image"], "/multimodal-generation/generation")
    )
    read_timeout = 360 if image_generation else 150
    try:
        with (
            httpx.Client(
                timeout=httpx.Timeout(150, connect=8, read=read_timeout),
                trust_env=False,
                follow_redirects=False,
                transport=transport,
            ) as client,
            client.stream(
                "GET" if download else "POST",
                pinned,
                headers=headers,
                extensions={"sni_hostname": url.raw_host.decode("ascii")},
                json=payload,
            ) as response,
        ):
            # 核对 HTTP 客户端实际发送的 JSON。请求成功不代表平台已授予权限。
            if (
                image_generation
                and payload.get("watermark_enabled") is False
                and json.loads(response.request.content).get("watermark_enabled") is not False
            ):
                raise StudioError("未能核实无水印请求参数，已停止使用该底片。")
            if not response.is_success:
                if download and response.status_code in (502, 503, 504):
                    raise TemporaryDownloadError(
                        f"{label}暂不可用（HTTP {response.status_code}）。"
                    )
                hint = {
                    400: "请求参数不受支持",
                    401: "该模型暂不可用，请选择其他模型",
                    403: "该模型暂不可用，请选择其他模型",
                    404: "模型服务暂不可用",
                    429: "服务繁忙，请稍后重试",
                }.get(response.status_code, "服务暂不可用")
                code = ""
                if not download and url.host == "open.bigmodel.cn":
                    code = _business_code(response)
                hint = {
                    "1305": "模型当前访问量过大",
                    "1302": "请求频率达到上限",
                    "1113": "账户余额不足",
                    "1308": "使用额度达到上限",
                    "1310": "周期使用额度达到上限",
                }.get(code, hint)
                suffix = f"，业务码 {code}" if code else ""
                raise ModelHTTPError(
                    f"{label}请求失败（HTTP {response.status_code}{suffix}），{hint}。",
                    response.status_code,
                    code,
                    _retry_after(response.headers.get("retry-after")),
                )
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                if len(data) + len(chunk) > limit:
                    raise StudioError(f"{label}响应过大。")
                data.extend(chunk)
            return bytes(data)
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        if download:
            raise TemporaryDownloadError(f"{label}网络异常，请稍后重试。") from None
        if not isinstance(exc, httpx.TimeoutException):
            raise StudioError(f"{label}连接失败，请检查网络。") from None
        if image_generation:
            raise ModelTimeout(
                "生图服务响应超时，结果和计费状态未知。请核对服务商记录后再试。"
            ) from None
        raise ModelTimeout(f"{label}请求超时，请检查网络或稍后重试。") from None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, UnicodeError, OSError):
        raise StudioError(f"{label}连接失败，请稍后重试或选择本地助手。") from None
