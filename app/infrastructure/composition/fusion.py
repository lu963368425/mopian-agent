"""场景、承托面和商品分层。反光与光影都在真实实物下方完成。"""

import hashlib
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from app.domain.design.art import SceneFusion
from app.domain.design.models import SIZE, Kind
from app.infrastructure.config import ASSETS
from app.infrastructure.rendering.layout import paste_checked

DIGESTS = {
    "apricot": "542130df3706a24990accbee3ce80ce63fb8b33e4563d0005ec837582d3e3bf2",
    "origami": "2c0d952a11987047904f6b64ce6f36cc9b976d90cb77f19cb43ef9d970125200",
    "board-11": "c9a8cc47bcf2c4b6a590d1b1c6f4c54e17bbd332e7190ed2363051565b690f8d",
    "board-19": "fc04e2954c29049c56eaa7b30cd7a53941589665a757fd5a37ab4f74fb882a4c",
    "sprig": "cdea74a6d788f0b6ac4c856c53341ceb6f85ebfe0edc5643f15a9f93e09b656d",
}
LZ = Image.Resampling.LANCZOS


@lru_cache(maxsize=5)
def asset(name):
    # 场景只接受固定的项目资产，损坏或缺失则省略道具。
    digest = DIGESTS[name]
    try:
        raw = (ASSETS / "props" / (name + ".png")).read_bytes()
        if hashlib.sha256(raw).hexdigest() == digest:
            with Image.open(BytesIO(raw)) as im:
                return im.convert("RGBA")
    except OSError:
        pass
    return None


def sample(bg, frame):
    """仅采样空景，不让包装的白标、标题改变光向。"""
    luma = np.asarray(bg.convert("L").resize((64, 64)), dtype="f")
    left, right = (np.median(luma[5:43, s]) for s in (slice(1, 23), slice(41, 63)))
    key = (
        ("left" if left > right else "right")
        if abs(left - right) > 6
        else ("right" if frame.stage and frame.stage.angle < 0 else "left")
    )
    surface = (
        frame.stage.surface
        if frame.stage
        else {"prism": "glass", "silk": "satin", "comic": "paper"}.get(frame.setting, "stone")
    )
    # 读取台面交界高度，背景太平时采用分镜的地平线估计俯角。
    grad = np.abs(np.diff(luma, axis=0))
    steps = np.percentile(grad[33:54], 40, axis=1)
    horizon = (
        (int(steps.argmax()) + 34) / 64
        if steps.max() > 6
        else (frame.stage.horizon / 100 if frame.stage else 0.75)
    )
    return SceneFusion(key=key, surface=surface, elevation=19 if horizon < 0.675 else 11)


def tint(bg, color, mask, box=None):
    bg.paste(color, box or (0, 0, *bg.size), mask)


def foliage(bg, frame, report, detail):
    # 前景焦外枝叶与墙面投影分开。投影方向跟随主光，保留中央的排版空间。
    atlas = asset("sprig")
    if atlas is None:
        return
    branch = atlas.crop((254, 84, 470, 384))
    sprig = branch.resize((367, 510), LZ).rotate(
        -43, expand=True, resample=Image.Resampling.BICUBIC
    )
    mask = Image.new("L", bg.size)
    if frame.anchor == "left":
        sprig = ImageOps.mirror(sprig)
    sx = SIZE - 387 if frame.anchor == "left" else 387 - sprig.width
    mask.paste(sprig.getchannel("A"), (sx + (29 if report.key == "left" else -29), SIZE - 373))
    tint(bg, "#49361a", mask.filter(ImageFilter.GaussianBlur(19)).point(lambda c: c // 4))
    fg = sprig.convert("RGBa").filter(ImageFilter.GaussianBlur(2 if detail else 5)).convert("RGBA")
    bg.paste(fg, (sx, SIZE - 402), fg)
    if not detail:
        hanging = (
            atlas.crop((535, 0, 760, 382))
            .resize((283, 481), LZ)
            .rotate(147, expand=True, resample=Image.Resampling.BICUBIC)
        )
        if frame.anchor == "left":
            hanging = ImageOps.mirror(hanging)
        hanging = hanging.convert("RGBa").filter(ImageFilter.GaussianBlur(4)).convert("RGBA")
        bg.paste(hanging, (-169 if frame.anchor == "left" else SIZE - 308, -184), hanging)
        # 背光边缘，用另一支叶片的轮廓模拟斜窗光。
        cast = atlas.crop((0, 119, 233, 370)).resize((790, 898), LZ).rotate(141, expand=True)
        mask = Image.new("L", bg.size)
        if report.key == "left":
            cast = ImageOps.mirror(cast)
        mask.paste(cast.getchannel("A"), (-398 if report.key == "left" else SIZE - 776, -456))
        tint(bg, "#673409", mask.filter(ImageFilter.GaussianBlur(31)).point(lambda c: c // 3))
    report.props.append("枝叶")


def setup(bg, plan, shot, frame, treatment, variant):
    report = sample(bg, frame)
    decorate = (
        plan.production.props
        and shot.kind not in plan.production.omit_props
        and treatment.mood != "quiet"
    )
    natural = plan.source.food or frame.setting == "botanical" or treatment.mood == "garden"
    if (
        decorate
        and natural
        and variant == 0
        and frame.anchor != "center"
        and shot.kind in (Kind.SCENE, Kind.DETAIL)
    ):
        foliage(bg, frame, report, shot.kind == Kind.DETAIL)
    board = (
        decorate
        and plan.source.food
        and shot.kind == Kind.SCENE
        and variant in (0, 2)
        and plan.creative.story.prop == "none"
    )
    return report, board


def support(bg, bounds, subject, report):
    """透视道具的俯角与地平线配对。以承托面的投影中心为接触点。"""
    from app.infrastructure.rendering.campaign import pack_position

    x, y, r, b = bounds
    if b < 1240 or r - x < 165 or b - y < 300:
        return bounds
    mesh = asset(f"board-{report.elevation}")
    if mesh is None:
        return bounds
    width = min(1350, max(600, round((r - x) * 1.53)))
    height = round(width * mesh.height / mesh.width)
    depth = round(height * (0.32 if report.elevation == 19 else 0.24))
    floor = min(b, SIZE - 35 - height + depth)
    if floor - y < (b - y) * 0.86:
        return bounds
    bounds = pack_position(subject, (x, y, r, floor))
    left = (x + r - width) // 2
    top = floor - depth
    base = mesh.resize((width, height), LZ)
    if report.key == "right":
        base = ImageOps.mirror(base)
    # 根据真实台面采光调节木板曝光，保持木纹。
    field = bg.crop((max(0, left), top, min(SIZE, left + width), top + height)).resize((12, 3))
    rgb = np.asarray(field, dtype="f").mean((0, 1))
    gain = np.clip(0.72 + rgb / 590, 0.77, 1.18)
    pixels = np.asarray(base).copy()
    pixels[:, :, :3] = np.clip(pixels[:, :, :3] * gain, 0, 255)
    base = Image.fromarray(pixels)
    alpha = base.getchannel("A")
    for shift, blur, amount in [(29, 22, 0.31), (8, 7, 0.48)]:
        layer = Image.new("L", bg.size)
        layer.paste(alpha, (left + (shift if report.key == "left" else -shift), top + shift // 2))
        tint(
            bg,
            "#2e1305",
            layer.filter(ImageFilter.GaussianBlur(blur)).point(lambda c, a=amount: c * a),
        )
    bg.paste(base, (left, top), alpha)
    report.props.append("木质托板")
    report.surface = "wood"
    return bounds


def shadows(bg, obj, bounds, report, lighting=None):
    """沿不透明轮廓求逐列落地点，接触暗部与远端虚影分别渲染。"""
    x, _, _, b = bounds
    w, h = obj.size
    alpha = obj.getchannel("A")
    visible = np.asarray(alpha) > 112
    if not visible.any():
        return
    # 只有靠近支撑平面的可见列产生接触阴影。保留斜底包装和分离的脚点。
    gaps = np.argmax(visible[::-1], axis=0)
    gaps = np.where(visible.any(axis=0), gaps, h)
    threshold = max(5, min(round(h * 0.054), 68))
    weight = np.maximum(0, 1 - gaps / threshold)
    report.contact_pixels = int(np.count_nonzero(weight))
    light = 1 if report.key == "left" else -1
    # 将真实轮廓向消失点压缩，按远近分两层虚化。
    reach = min(245, max(45, int(h * 0.21)))
    depth = min(180, max(35, int(h * (0.09 if report.elevation == 11 else 0.15))))
    spread = reach * light
    mask = alpha.resize((w, depth), LZ)
    skew = spread / depth
    local = mask.transform(
        (w + reach, depth),
        Image.Transform.AFFINE,
        (1, skew, -max(spread, 0), 0, 1, 0),
        resample=Image.Resampling.BILINEAR,
    )
    backlit = lighting and lighting.backlit
    if backlit:
        local = ImageOps.flip(local)
    near = Image.new("L", (SIZE // 2, SIZE // 2))
    near.paste(
        local.resize((local.width // 2, max(1, depth // 2)), LZ),
        ((x + min(spread, 0)) // 2, (b if backlit else b - depth) // 2),
    )
    softness = lighting.softness if lighting else 1
    shadow = near.filter(ImageFilter.GaussianBlur(max(5, depth / 11) * softness)).resize(bg.size)
    shadow = shadow.point(lambda c: c * 0.32 / softness**0.38)
    tint(bg, "#26110e", shadow)
    # 接触线不越过底部的实际轮廓，边缘强度随距离平滑下降。
    top = max(0, b - threshold - 52)
    end = min(SIZE, b + 49)
    dy = np.arange(top, end, dtype="f")[:, None] - (b - gaps)
    for sigma, blur, opacity in [(22, 16, 139), (6, 3, 172)]:
        body = opacity * np.exp(-0.5 * ((dy - 2) / sigma) ** 2) * np.sqrt(weight)
        region = Image.new("L", (SIZE, end - top))
        region.paste(Image.fromarray(body.astype("uint8")), (x, 0))
        tint(bg, "#260e07", region.filter(ImageFilter.GaussianBlur(blur)), (0, top, SIZE, end))


def reflected(bg, obj, bounds, report):
    """仅在支撑面内反射原商品，粗糙面保留宽而淡的环境色，玻璃保留镜像细节。"""
    x, _, _, b = bounds
    gain, blur, reach = {
        "glass": (0.46, 3, 160),
        "stone": (0.32, 7, 133),
        "oak": (0.20, 12, 92),
        "paper": (0.10, 16, 80),
        "satin": (0.23, 12, 115),
        "wood": (0.25, 8, 43),
    }[report.surface]
    length = min(SIZE - b, reach, obj.height)
    if length <= 3:
        return
    tile = ImageOps.flip(obj.crop((0, obj.height - length, obj.width, obj.height)))
    # 预乘 alpha 后模糊，透明背景不产生黑边。
    tile = tile.convert("RGBa").filter(ImageFilter.GaussianBlur(blur)).convert("RGBA")
    fade = np.linspace(1, 0, length, dtype="f")[:, None] ** 1.65
    mask = Image.fromarray(np.uint8(gain * fade * np.asarray(tile.getchannel("A"))))
    bg.paste(tile, (x, b), mask)
    report.reflection = gain if mask.getbbox() else 0


def grounded(bg, subject, bounds, report, receiver=None, *, lighting=None):
    """仅修改背景像素。最终执行原图覆盖和逐像素核验。"""
    x, y, r, b = bounds
    obj = subject.resize((r - x, b - y), LZ)
    # 从包装边缘采样反射色，只铺在其背后的墙面，不改商标和印刷色。
    veil = obj.convert("RGBa").resize((max(1, obj.width // 4), max(1, obj.height // 4)), LZ)
    plate = Image.new("RGBa", (SIZE // 4, SIZE // 4))
    plate.paste(veil, (x // 4, y // 4))
    glow = plate.filter(ImageFilter.GaussianBlur(19)).resize(bg.size).convert("RGBA")
    spill = glow.getchannel("A").point(lambda a: a * 0.24)
    # 限定在商品列，不能染到已排好的标题。
    clip = (max(0, x - 36), max(0, y - 24), min(SIZE, r + 36), b)
    bg.paste(glow.crop(clip), clip, spill.crop(clip))
    plane = bg.copy() if receiver is not None else bg
    reflected(plane, obj, bounds, report)
    shadows(plane, obj, bounds, report, lighting)
    if receiver is not None:
        # 台面投影在前沿截止，不把包装倒影画到立面和前景上。
        bg.paste(plane, (0, 0), receiver)
        plane.close()
    return obj, paste_checked(bg, obj, bounds)
