"""固定入口、显式版本和精确变量契约，所有请求只读进程启动时的快照。"""

import hashlib
import re
import tomllib
from pathlib import Path
from string import Template
from types import MappingProxyType

from app.application.harness import active

CONTRACTS = {
    "agent": (),
    **{"role_" + key: () for key in ("product", "retrieval", "marketing", "visual", "quality")},
    "direction": (),
    "ad_copy": ("context",),
    "ad_feature": ("context",),
    "ad_judge": ("ballot",),
    "ad_observe": ("facts",),
    "ad_angles": ("brief",),
    "ad_blind": ("ballot",),
    "concept": ("brief",),
    "story": (),
    "reference": ("count",),
    "standalone": (),
    "category": (),
    "review": ("titles",),
    "empty_scene": (),
    "particles": ("shape",),
    "edit": (),
    "stage": ("base", "corner"),
    "shoot": ("color", "material", "horizon", "lens", "source", "side", "fill", "anchor"),
    "image": ("stage",),
    "default_scene": ("scene", "composition"),
}


class PromptRegistry:
    def __init__(self, path: Path):
        with path.open("rb") as f:
            rows = tomllib.load(f)
        if rows.keys() != CONTRACTS.keys():
            raise ValueError("提示词清单与后端契约不一致")
        templates, versions = {}, {}
        for name, row in rows.items():
            raw = row["body"].strip()
            template = Template(raw)
            if (
                not raw
                or not template.is_valid()
                or set(template.get_identifiers()) != set(CONTRACTS[name])
            ):
                raise ValueError(f"提示词参数不匹配 {name}")
            if not re.fullmatch(r"v[1-9][0-9]*", row["version"]):
                raise ValueError(f"无效提示词版本 {name}")
            templates[name] = template
            versions[name] = row["version"] + "-" + hashlib.sha256(raw.encode()).hexdigest()[:12]
        self._templates = templates
        self.versions = MappingProxyType(versions)

    def render(self, name, **data):
        if set(data) != set(CONTRACTS[name]):
            raise ValueError(f"提示词变量不匹配 {name}")
        if run := active.get():
            run.prompts[name] = self.versions[name]
        return self._templates[name].substitute(data)


registry = PromptRegistry(Path(__file__).resolve().parents[3] / "configs" / "prompts.toml")
prompt = registry.render
