"""从本地任务和已下载的设计方案复核颗粒，导出取样图和掩膜，无需再次推理。"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from app.application.product.particles import decode_mask, extract, verified_tile
from app.application.product.product_source import verify_cutout
from app.domain.design.models import DesignPlan


def export(cutout: Path, archive: Path, output: Path):
    with ZipFile(archive) as package:
        plan = DesignPlan.model_validate_json(package.read("设计方案.json"))
    with Image.open(cutout) as src:
        original = src.convert("RGBA")
    verify_cutout(plan, original)
    if not plan.source or not plan.source.instances:
        raise ValueError("此作品没有可复核的袋内实例")
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    with ZipFile(output / "实拍颗粒与分割记录.zip", "x") as bundle:
        for i, row in enumerate(plan.source.instances, 1):
            name = f"{i:02}"
            raw = extract(original, row, raw=True)
            mask = decode_mask(row, raw.size)
            mask.save(output / f"mask-{name}.png")
            # 清空轮廓外的隐藏颜色，保持可见像素不变。
            raw.paste((0, 0, 0, 0), mask=mask.point(lambda v: 255 - v))
            raw.save(output / f"instance-{name}.png")
            for kind in ["mask", "instance"]:
                path = output / f"{kind}-{name}.png"
                bundle.write(path, path.name)
            record = row.model_dump(exclude={"mask"})
            record["id"] = i
            if row.status != "reject":
                tile = verified_tile(original, row)
                x, y, r, b = row.box
                if row.circle:
                    dx, dy, radius = row.circle
                    x, y = x + dx - radius, y + dy - radius
                    r, b = x + 2 * radius + 1, y + 2 * radius + 1
                area = np.array(original.crop((x, y, r, b)))
                visible = np.asarray(tile.getchannel("A")) > 0
                if not visible.any() or not np.array_equal(
                    area[visible], np.asarray(tile)[visible]
                ):
                    raise ValueError("颗粒取样与原图不一致")
                record["sample_box"] = [x, y, r, b]
                record["verified_pixels"] = int(visible.sum())
                tile.paste((0, 0, 0, 0), mask=tile.getchannel("A").point(lambda v: 0 if v else 255))
                path = output / f"selected-{name}.png"
                tile.save(path)
                bundle.write(path, path.name)
            rows.append(record)
        report = output / "instances.json"
        report.write_text(
            json.dumps(
                {
                    "cutout_sha256": plan.source.cutout_sha256,
                    "dimensions": original.size,
                    "locator": plan.source.locator,
                    "vision_points": plan.source.vision_points,
                    "instances": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        bundle.write(report, report.name)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cutout", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for item in export(args.cutout, args.archive, args.output):
        print(item["id"], item["box"], item["reason"], item.get("verified_pixels", ""))
