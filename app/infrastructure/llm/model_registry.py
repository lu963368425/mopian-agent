"""启动时构建只读路由表。只有公开 ID 和显示名可以发给客户端。"""

import os
import tomllib
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field

from app.domain.design.models import StudioError
from app.infrastructure.config import MarketSettings, Settings
from app.infrastructure.llm.model_connection import LOCAL, parse_url


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    name: str = Field(min_length=1, max_length=48)
    endpoint: str
    model: str = Field(pattern=r"^\S{1,200}$")
    key_env: str = Field(pattern=r"^STUDIO_[A-Z0-9_]+_KEY$")


class CatalogEntry(ModelEntry):
    native_tools: bool = True
    thinking: bool | None = None


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: list[CatalogEntry] = Field(default_factory=list)
    image_models: list[ModelEntry] = Field(default_factory=list)


class LegacyConnection(BaseModel):
    url: str
    model: str
    key: str = Field(repr=False)
    active: bool = False


class LegacyConfig(BaseModel):
    connections: dict[Literal["chat", "image"], LegacyConnection]
    markets: MarketSettings = Field(default_factory=MarketSettings)


def read_legacy(cfg: Settings) -> Settings:
    """由管理员显式开启。旧连接只能整组回退，避免把旧密钥发往新地址。"""
    folder = cfg.data / ".secrets"
    try:
        cipher = Fernet((folder / "models.key").read_bytes())
        saved = LegacyConfig.model_validate_json(
            cipher.decrypt((folder / "models.enc").read_bytes())
        )
    except (OSError, ValueError, InvalidToken):
        raise StudioError("旧配置无法读取，请检查 models.key 和 models.enc。") from None
    changes = {}
    for slot, item in saved.connections.items():
        fields = {slot + "_" + name: getattr(item, name) for name in ("url", "model", "key")}
        if item.active and not any(getattr(cfg, name) for name in fields):
            changes.update(fields)
    if cfg.markets == MarketSettings():
        changes["markets"] = saved.markets
    return replace(cfg, **changes)


@dataclass(frozen=True)
class ImageRoute:
    name: str
    url: str = ""
    model: str = ""
    key: str = field(default="", repr=False)


@dataclass(frozen=True)
class Route:
    id: str
    name: str
    settings: Settings
    # 旧版单选路由的 search_mode 为空，仍使用原有的检索约定。
    search_mode: str = ""
    image_id: str = ""
    image_name: str = ""
    search_name: str = ""

    @property
    def mode(self):
        return "model" if self.settings.enabled or self.image_id == "edit" else "local"


def validate(cfg):
    for slot in ("chat", "vision", "image", "reference", "edit"):
        url, model, key = (getattr(cfg, f"{slot}_{field}") for field in ("url", "model", "key"))
        if not (url or model or key):
            continue
        if not url or not model or (parse_url(url).host not in LOCAL and not key):
            raise StudioError(f"请补齐服务端 STUDIO_{slot.upper()} 的地址、模型和密钥。")
        if key and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
            raise StudioError("请检查后端模型密钥格式。")
    m = cfg.markets
    if cfg.shopping and (
        (m.taobao or m.jd)
        and not (m.onebound_key and m.onebound_secret)
        or m.amazon
        and not m.scrapely_key
    ):
        raise StudioError("已启用的图搜平台缺少服务端凭据。")


class ModelRegistry:
    def __init__(self, defaults: Settings):
        self.defaults = defaults
        cfg = read_legacy(defaults) if defaults.use_legacy else defaults
        validate(cfg)
        online = []
        catalog = Catalog()
        if cfg.chat_model:
            online.append(Route("chat", cfg.chat_name, cfg))
        if cfg.catalog:
            try:
                catalog = Catalog.model_validate(tomllib.loads(cfg.catalog.read_text("utf-8")))
            except (OSError, ValueError):
                raise StudioError("无法读取后端模型目录，请检查 TOML 文件及字段。") from None
            reserved = {"auto", "local", "chat", "public"}
            for entry in catalog.models:
                if entry.id in reserved:
                    raise StudioError("模型目录使用了重复或保留的 ID。")
                reserved.add(entry.id)
                key = os.getenv(entry.key_env, "").strip()
                if not key:
                    continue
                settings = replace(
                    cfg,
                    chat_key=key,
                    chat_url=entry.endpoint,
                    chat_model=entry.model,
                    chat_name=entry.name,
                    native_tools=entry.native_tools,
                    chat_thinking=entry.thinking,
                )
                validate(settings)
                online.append(Route(entry.id, entry.name, settings))

        # auto 保留后端的图片和检索能力。local 从空配置构建，不能继承任何凭据。
        automatic = online[0].settings if online else cfg
        if cfg.shopping and cfg.discovery:
            public = Settings(
                data=cfg.data,
                limits=cfg.limits,
                shopping=True,
                context_window=cfg.context_window,
                vector_search=cfg.vector_search,
                discovery=cfg.discovery,
                market_ingest=cfg.market_ingest,
                mysql_ingest=cfg.mysql_ingest,
                semantic_search=cfg.semantic_search,
                multichannel=cfg.multichannel,
            )
            online.append(Route("public", "公开检索 · 本地生成", public))
        self.routes = MappingProxyType(
            {
                "auto": Route("auto", "自动选择", automatic),
                **{item.id: item for item in online},
                "local": Route(
                    "local",
                    "本地助手",
                    Settings(
                        data=cfg.data,
                        limits=cfg.limits,
                        multichannel=cfg.multichannel,
                        context_window=cfg.context_window,
                    ),
                ),
            }
        )
        # 仅保留当前维度的设置；组合时从后端基准配置取值，永不修改共享路由。
        self.chat_names = MappingProxyType(
            {k: r.name for k, r in self.routes.items() if k != "public"}
        )
        self.base = cfg
        images = {}
        if cfg.enabled:
            label = "GLM-Image" if cfg.image_model.lower() == "glm-image" else "默认生图模型"
            images["image"] = ImageRoute(label, cfg.image_url, cfg.image_model, cfg.image_key)
        if cfg.edit_model:
            label = "Qwen-Image-Edit" if cfg.edit_model.startswith("qwen-image") else "多图编辑模型"
            images["edit"] = ImageRoute(label, cfg.edit_url, cfg.edit_model, cfg.edit_key)
        reserved_images = {"image", "local", "edit", "auto"}
        for item in catalog.image_models:
            if item.id in reserved_images:
                raise StudioError("生图目录使用了重复或保留的 ID。")
            reserved_images.add(item.id)
            key = os.getenv(item.key_env, "").strip()
            if key:
                validate(
                    replace(cfg, image_url=item.endpoint, image_model=item.model, image_key=key)
                )
                images[item.id] = ImageRoute(item.name, item.endpoint, item.model, key)
        images["local"] = ImageRoute("本地合成")
        self.images = MappingProxyType(images)
        searches = {"auto": "自动检索"}
        if cfg.vector_search:
            searches["local"] = "仅本地双库"
        if cfg.shopping:
            searches["web"] = "联网检索"
        searches["off"] = "关闭检索"
        self.search_names = MappingProxyType(searches)
        self.default_id = cfg.default_id
        if self.default_id not in self.routes:
            raise StudioError("STUDIO_DEFAULT_MODEL 未指向可用模型。")

    def resolve(self, model_id: str = "") -> Route:
        route = self.routes.get(model_id or self.default_id)
        if route is None:
            raise StudioError("所选模型不可用，请刷新页面后重新选择。")
        return route

    def view(self):
        return {
            "default_id": self.default_id,
            "models": [{"id": item.id, "name": item.name} for item in self.routes.values()],
        }

    def options(self):
        """公开目录只包含用于选择的 ID 与显示名。"""

        def choices(items):
            return [{"id": k, "name": v} for k, v in items.items()]

        chat = "local" if self.default_id == "public" else self.default_id
        image = "edit" if "edit" in self.images else next(iter(self.images))
        search = "auto"
        if self.default_id in {"local", "public"}:
            image = "local"
        if self.default_id == "local":
            search = "local" if "local" in self.search_names else "off"
        return {
            "defaults": {"chat_model_id": chat, "image_model_id": image, "search_mode": search},
            "chat_models": choices(self.chat_names),
            "image_models": choices({key: v.name for key, v in self.images.items()}),
            "search_modes": choices(self.search_names),
        }

    def combine(self, chat_model_id: str, image_model_id: str, search_mode: str) -> Route:
        if (
            chat_model_id not in self.chat_names
            or image_model_id not in self.images
            or search_mode not in self.search_names
        ):
            raise StudioError("所选对话、生图或检索选项不可用，请刷新后重新选择。")
        chat = self.routes[chat_model_id].settings
        image = self.images[image_model_id]
        cfg = self.base
        edit = image_model_id == "edit"
        online = image_model_id != "local"
        web = search_mode in {"auto", "web"} and cfg.shopping
        vectors = search_mode in {"auto", "local"} and cfg.vector_search
        snapshot = replace(
            cfg,
            chat_url=chat.chat_url,
            chat_key=chat.chat_key,
            chat_model=chat.chat_model,
            chat_name=chat.chat_name,
            native_tools=chat.native_tools,
            chat_thinking=chat.chat_thinking,
            image_url="" if edit else image.url,
            image_key="" if edit else image.key,
            image_model="" if edit else image.model,
            glm_watermark_free=cfg.glm_watermark_free and image.key == cfg.image_key,
            edit_url=image.url if edit else "",
            edit_model=image.model if edit else "",
            edit_key=image.key if edit else "",
            edit_feature=edit and cfg.edit_feature,
            vision_url=cfg.vision_url if online else "",
            vision_model=cfg.vision_model if online else "",
            vision_key=cfg.vision_key if online else "",
            reference_url=cfg.reference_url if online and search_mode != "off" else "",
            reference_model=cfg.reference_model if online and search_mode != "off" else "",
            reference_key=cfg.reference_key if online and search_mode != "off" else "",
            shopping=web,
            vector_search=vectors,
            semantic_search=vectors and cfg.semantic_search,
            multichannel=vectors and cfg.multichannel,
            discovery=cfg.discovery if web else (),
            market_ingest=cfg.market_ingest if web else (),
            markets=cfg.markets if web and not cfg.discovery else MarketSettings(),
        )
        return Route(
            chat_model_id,
            chat.chat_name if chat.chat_model else "本地助手",
            snapshot,
            search_mode,
            image_model_id,
            image.name,
            self.search_names[search_mode],
        )
