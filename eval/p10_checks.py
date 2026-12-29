"""两组额外诊断。绝不以图库高清源图替换 142 款正式盲测的查询。"""

import json

from PIL import Image

from app.infrastructure.llm.art_provider import _layout

ROLES = ("scene", "feature", "detail")


def replay():
    meta = {
        "reference": 1,
        "height": 88,
        "anchor": "left",
        "light": "warm",
        "foreground": "empty",
        "typography": "line",
        "emphasis": "feature",
    }
    head = {"family": "beauty", "prop": "none"}
    rows = {
        "scene": {"anchor": "right", "focus": "occasion", "flow": "column", "scale": 86},
        "feature": {"anchor": "left", "focus": "feature", "flow": "diagonal"},
        "detail": {"anchor": "center", "focus": "detail", "flow": "orbit"},
    }
    story = {**head, **rows}
    cases = {
        "标准响应": {"story": story},
        "双层对象": {"story": {"story": story}},
        "兼容键名": {"storyboard": story},
        "字符串对象": {"story": json.dumps(story)},
        "对象内分镜": {"story": {**head, "frames": rows}},
        "按角色排列的数组": {
            "story": {**head, "frames": [{"role": k, **v} for k, v in rows.items()]}
        },
        "分镜与版式同层": story,
        "编号与高度含单位": {"reference": "1", "height": "88%", "story": story},
        "可选角度越界": {"story": {**story, "feature": {**rows["feature"], "lift": 10}}},
        "字段百分号": {"story": {**story, "scene": {**rows["scene"], "scale": "86%"}}},
        "中文枚举": {
            "story": {**story, "detail": {"anchor": "居中", "focus": "细节", "flow": "错落特写"}}
        },
        "不完整可选布景": {
            "story": {**story, "scene": {**rows["scene"], "stage": {"pattern": "orbit"}}}
        },
    }
    unsafe = {
        "无效位置": {**story, "scene": {"anchor": "any", "focus": "name"}},
        "插入文案": {**story, "scene": {**rows["scene"], "copy": "do_not_print"}},
        "伪造已审标志": {**story, "recovered_roles": []},
        "外部资源": {**story, "external": "do_not_print"},
        "重复角色": {**story, "frames": {"scene": rows["scene"]}},
        "空对象": {},
    }

    def parse(fields):
        try:
            obj = _layout({**meta, **fields}).story
        except (ValueError, TypeError):
            return []
        if not obj:
            return []
        if "do_not_print" in obj.model_dump_json():
            raise ValueError("分镜越权")
        return [
            r
            for r in ROLES
            if r not in obj.recovered_roles
            and all(getattr(getattr(obj, r), k) == rows[r][k] for k in ("anchor", "focus", "flow"))
        ]

    blocked = {k: "scene" not in parse({"story": v}) for k, v in unsafe.items()}
    if not all(blocked.values()):
        raise ValueError("错误采纳无效分镜")
    return {"normal": {k: parse(v) for k, v in cases.items()}, "blocked": blocked}


def resolution():
    from app.application.product.original import verify_master
    from app.domain.design.models import StudioError

    from .blind import load_blind
    from .suite import digest, load_cases
    from .trial import EXPANDED

    def accept(low, high):
        try:
            verify_master(low, high)
        except StudioError:
            return False
        return True

    def load(item):
        path = EXPANDED / "queries" / item["id"]
        if digest(path) != item["sha256"]:
            raise ValueError("输入不一致")
        with Image.open(path) as photo:
            return photo.convert("RGBA")

    cases = load_cases() + load_blind()
    outcomes = {}
    for i, case in enumerate(cases):
        with load(case) as photo:
            if min(photo.size) < 256:
                continue
            small = photo.resize((photo.width // 2, photo.height // 2), Image.Resampling.LANCZOS)
            wrong = next(
                cases[j % len(cases)]
                for j in range(i + 1, i + len(cases))
                if cases[j % len(cases)]["category"] == case["category"]
            )
            with load(wrong) as other:
                outcomes[case["id"]] = {
                    "same": accept(small, photo),
                    "wrong": accept(small, other.resize(photo.size, Image.Resampling.LANCZOS)),
                    "upscaled": accept(small, small.resize(photo.size, Image.Resampling.BICUBIC)),
                }
    return outcomes


if __name__ == "__main__":
    from .suite import RUNS, read, save

    out = RUNS / "p10"
    old = read(out / "replay-p9.json")
    current = replay()
    if set(current["normal"]) != set(old["normal"]):
        raise ValueError("回放用例不一致")
    trials = resolution()
    save(out / "checks.json", {"before": old, "after": current, "origin": trials})
    print(
        {k: sum(v[k] for v in trials.values()) for k in ["same", "wrong", "upscaled"]}, len(trials)
    )
    print([sum(len(x) == 3 for x in t["normal"].values()) for t in (old, current)])
