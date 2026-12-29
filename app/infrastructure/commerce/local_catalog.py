"""离线商品清单读取器。只解析清单所在目录内的本地静态图片。"""

import csv
import json
from pathlib import Path, PureWindowsPath

from PIL import Image
from pydantic import ValidationError

from app.domain.catalog.catalog import FileRejected, ProductRecord
from app.domain.design.models import MAX_BYTES, StudioError
from app.infrastructure.vision.local import decode


def _csv_rows(stream):
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames
    if not fields or len(set(fields)) != len(fields):
        raise StudioError("CSV 需要唯一的列名。")
    for n, row in enumerate(reader, 2):
        if None in row or None in row.values():
            yield n, None
            continue
        for k in ("main_images", "detail_images"):
            value = row.pop(k, "").strip()
            row[k] = value.split("|") if value else []
        if not row.get("sku_id", "").strip():
            row.pop("sku_id", None)
        flag = row.get("approved", "").strip().lower()
        if flag in {"true", "false", "1", "0"}:
            row["approved"] = flag in {"true", "1"}
        yield n, row


def _rows(stream, suffix):
    if suffix == ".csv":
        yield from _csv_rows(stream)
    elif suffix == ".jsonl":
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (ValueError, RecursionError):
                value = None
            yield n, value
    elif suffix == ".json":
        rows = json.load(stream)
        if not isinstance(rows, list):
            raise StudioError("JSON 清单顶层应为商品数组。")
        yield from enumerate(rows, 1)
    else:
        raise StudioError("清单支持 .json、.jsonl 或 .csv 格式。")


def read_catalog(path: Path):
    """逐行校验。只返回错误字段名，不回显原始记录、密钥或本地路径。"""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for n, raw in _rows(stream, path.suffix.lower()):
            try:
                product = ProductRecord.model_validate(raw)
            except ValidationError as exc:
                field = exc.errors(include_input=False)[0]["loc"]
                key = field[0] if field and field[0] in ProductRecord.model_fields else "record"
                yield n, None, f"invalid_{key}"
                continue
            yield n, product, ""


def read_photo(root: Path, name: str) -> Image.Image:
    rel = Path(name)
    if (
        rel.is_absolute()
        or PureWindowsPath(name).anchor
        or ".." in rel.parts
        or ":" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise FileRejected("unsafe_path")
    try:
        photo = (root / rel).resolve()
        if not photo.is_relative_to(root):
            raise FileRejected("unsafe_path")
        if not photo.is_file():
            raise FileRejected("missing_file")
        if photo.stat().st_size > MAX_BYTES:
            raise FileRejected("file_too_large")
        with photo.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
    except (OSError, RuntimeError, ValueError):
        raise FileRejected("unreadable_file") from None
    if len(data) > MAX_BYTES:
        raise FileRejected("file_too_large")
    try:
        return decode(data, min_side=160)
    except StudioError:
        raise FileRejected("invalid_image") from None
