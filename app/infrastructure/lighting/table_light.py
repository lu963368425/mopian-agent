"""同一空景驱动釉面、纸面、食物与台面的局部光照。包装印刷色不参与调光。"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from app.domain.design.art import TableLight
from app.domain.design.models import StudioError
from app.infrastructure.rendering.layout import UnsafeLayout


@dataclass(frozen=True)
class Lighting:
    ambient: tuple[int, int, int]
    direction: int
    modifier: str
    backlit: bool
    reflection: float
    elevation: int
    paper: bool

    @property
    def softness(self):
        return {"strip": 0.6, "window": 1.0, "diffuse": 1.7}[self.modifier]

    @property
    def fill(self):
        return np.clip(np.mean(self.ambient) / 206, 0.46, 1.15)


def sample_table(bg, c, report, cam):
    """从未叠加商品的局部承托面读取环境色，避开墙面和外侧边框。"""
    x, y, r, b = c.tray
    if not (0 <= x < r <= bg.width and 0 <= y < b <= bg.height):
        raise UnsafeLayout("器皿区域越界。")
    patch = bg.crop((x, max(y, b - round((r - x) * 0.14)), r, min(b + 24, bg.height)))
    surface = tuple(int(v) for v in np.median(np.asarray(patch.resize((17, 5))), axis=(0, 1)))
    reflect = {
        "glass": 0.36,
        "paper": 0.025,
        "wood": 0.08,
        "oak": 0.07,
        "stone": 0.13,
        "satin": 0.12,
    }[report.surface]
    if cam and c.layout == "daylight" and cam.surface in ("ceramic", "marble"):
        reflect = 0.23
    return Lighting(
        surface,
        1 if report.key == "left" else -1,
        cam.modifier if cam else "window",
        bool(cam and cam.backlit),
        reflect,
        report.elevation,
        c.serving == "boat",
    )


def field(mask, blur=0, dx=0, dy=0):
    """零填充平移，不能从图像另一边卷入阴影。"""
    if dx or dy:
        shifted = Image.new("L", mask.size)
        shifted.paste(mask, (dx, dy))
        mask = shifted
    if blur:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(mask, dtype="f") / 255


def illuminate_food(tile, distance, near, light, diameter):
    """只施加平滑的标量曝光，保留真实纹理和透明度。禁止逐色补画。"""
    h, w = tile.height, tile.width
    u = np.linspace(-1, 1, w, dtype="f")[None, :] * light.direction
    v = np.arange(h, dtype="f")[:, None] / diameter
    # 釉面回光留在下缘。前沿遮蔽与相邻颗粒投影在接触处最深。
    edge = np.exp(-np.maximum(0, distance) / (diameter * 0.065))
    shade = np.clip((u * 0.45 + v - 0.2), 0, 1)
    key = 0.048 * np.exp(-((u + 0.53) ** 2 + (v - 0.2) ** 2) * 3)
    gain = 1 + key - (0.08 / light.softness**0.45) * shade + 0.055 * (light.fill - 1)
    # 浅色折纸产生宽柔的下方补光，釉面只在靠近碗沿处有较窄的反射。
    height = distance / diameter
    if light.paper:
        gain += 0.058 * light.fill * np.exp(-np.abs(height) / 0.32)
    else:
        gain += 0.047 * light.fill * np.exp(-(((height - 0.12) / 0.075) ** 2)) * (0.7 + 0.3 * u)
    gain -= 0.18 * edge + 0.24 * near
    if light.backlit:
        gain += 0.035 * np.exp(-v * 6)
    gain = np.clip(gain, 0.74, 1.055)
    px = np.array(tile)
    px[:, :, :3] = np.clip(np.rint(px[:, :, :3] * gain[:, :, None]), 0, 255).astype("uint8")
    return Image.fromarray(px)


def verify_exposure(source, result):
    """逐像素求三个通道允许的共同增益交集，计入 8 位舍入和高光饱和。"""
    if source.mode != "RGBA" or result.mode != "RGBA" or result.size != source.size:
        raise StudioError("食品曝光改变了画面范围。")
    before, after = np.asarray(source), np.asarray(result)
    if not np.array_equal(before[:, :, 3], after[:, :, 3]):
        raise StudioError("食品曝光改变了实拍轮廓。")
    # 原通道为零时结果也必须为零，不能引入其他颜色。
    visible = before[:, :, 3] > 0
    a, b = before[visible, :3].astype("f"), after[visible, :3].astype("f")
    lower = np.max((b - 0.5001) / np.maximum(a, 1), axis=1)
    upper = np.min(np.where((b == 255) | (a == 0), np.inf, (b + 0.5001) / np.maximum(a, 1)), axis=1)
    if np.any((a == 0) & (b != 0)) or np.any(np.maximum(0.74, lower) > np.minimum(1.055, upper)):
        raise StudioError("食品像素不符合原始取样与允许的明暗变化。")


def finish_vessel(obj, light, boat, inner, food, food_color):
    """沿曲面建立窄高光，折纸采用分面漫反射。阴影只落在食物下方的内壁。"""
    w, h = obj.size
    y, x = np.ogrid[:h, :w]
    u = ((x.astype("f") + 0.5) / w - 0.5) * 2 * light.direction
    v = (y.astype("f") + 0.5) / h
    ambient = np.asarray(light.ambient, dtype="f")
    white = np.clip((ambient - ambient.mean()) / 255, -0.38, 0.38)
    strength = 1 / light.softness**0.5
    exposure = 0.91 + 0.095 * light.fill
    pixels = np.array(obj)
    rgb = pixels[:, :, :3].astype("f")
    if boat:
        # 左右折角亮度不同，折纸保留纤维的低反差，不模拟镜面条纹。
        side = np.where(np.abs(u) > 0.74, np.sign(u), u * 0.52)
        gain = exposure + strength * (0.11 - 0.13 * v - 0.135 * side)
        shine = 0
    else:
        incidence = np.sqrt(np.maximum(0, 1 - u * u))
        gain = exposure + strength * (0.06 * incidence - 0.125 * u - 0.16 * v)
        line = np.exp(-(((u + 0.53 + 0.13 * v) / (0.083 * light.softness)) ** 2))
        shine = 0.35 * line * np.exp(-(((v - 0.27) / 0.26) ** 2)) + 0.1 * (1 - incidence) ** 3
        shine *= np.clip(1.2 - 0.4 * light.softness, 0.42, 1)
    reflect = np.clip((v - 0.55) * 2, 0, 1)
    rgb *= gain[..., None] * (1 + (0.10 + 0.21 * reflect[..., None]) * white)
    rgb += (255 - rgb) * np.asarray(shine)[..., None]
    # 食物的色彩仅作为器皿近处的低频环境反射。
    bounce = field(food, max(3, w * 0.046), 0, round(w * 0.042))
    rgb += (food_color - rgb) * bounce[..., None] * (0.115 if boat else 0.18)
    small = field(food, w * 0.009, round(light.direction * w * 0.006), round(w * 0.008))
    wide = field(
        food, w * 0.022 * light.softness, round(light.direction * w * 0.028), round(w * 0.018)
    )
    rgb *= 1 - (inner * (0.34 * small + 0.36 * wide))[..., None]
    pixels[:, :, :3] = np.uint8(np.clip(rgb, 0, 255))
    return Image.fromarray(pixels)


def ground_vessel(bg, rect, obj, silhouette, light, report, count, boat, product, tiers):
    """从器皿的底足和组合轮廓求接触线、远端投影与粗糙台面反射。"""
    x, _y, r, b = rect
    w, h = obj.size
    pad = round(0.29 * w)
    x0, x1 = max(0, x - pad), min(bg.width, r + pad)
    if product[0] >= r:
        x1 = min(x1, product[0])
    elif product[2] <= x:
        x0 = max(x0, product[2])
    else:
        raise UnsafeLayout("器皿与包装所在区域重叠。")
    y0, y1 = max(0, b - round(0.26 * w)), min(bg.height, b + round(0.19 * w))
    dx = x - x0
    dy = b - y0
    foot = np.asarray(obj.getchannel("A")) > 152
    gap = np.where(foot.any(axis=0), foot[::-1].argmax(axis=0), h)
    edge = np.maximum(0, 1 - gap / max(4, h * (0.045 if boat else 0.105)))
    contact = int(np.count_nonzero(edge))
    if contact < w * 0.06:
        raise UnsafeLayout("器皿没有可靠落脚点。")
    report.table = TableLight(
        material="paper" if boat else "glaze",
        modifier=light.modifier,
        ambient=light.ambient,
        count=count,
        tiers=tiers,
        contact=contact,
        reflection=light.reflection,
        backlit=light.backlit,
    )
    region = bg.crop((x0, y0, x1, y1))
    size = region.size
    depth = min(dy - 2, round(w * (0.19 if light.elevation >= 19 else 0.123)))
    reach = round(0.195 * w) * light.direction
    # 按组合高度压缩并斜投，逆光时投影落向前方。
    cast = silhouette.resize((w, depth), Image.Resampling.BILINEAR).transform(
        (w + abs(reach), depth),
        Image.Transform.AFFINE,
        (1, reach / depth, -max(0, reach), 0, 1, 0),
        resample=Image.Resampling.BILINEAR,
    )
    projected = Image.new("L", size)
    if light.backlit:
        cast = ImageOps.flip(cast)
    projected.paste(cast, (dx + min(0, reach), dy if light.backlit else dy - depth))
    broad = field(projected, w * 0.047 * light.softness)
    tight = field(projected, w * 0.019 * light.softness)
    z = np.arange(size[1], dtype="f")[:, None] - dy
    fall = np.exp(-np.abs(z) / (w * 0.075))
    occlusion = (broad * (1 - fall) + tight * fall) * (0.4 / light.softness**0.48)
    patch = np.asarray(region, dtype="f").copy()
    length = min(size[1] - dy, h)
    if length > 0:
        folded = ImageOps.flip(obj.crop((0, h - length, w, h))).convert("RGBa")
        blur = max(1, w * (0.037 - 0.087 * light.reflection))
        reflection = np.asarray(
            folded.filter(ImageFilter.GaussianBlur(blur)).convert("RGBA"), dtype="f"
        )
        fade = (1 - np.arange(length, dtype="f")[:, None] / length) ** 2
        reflect = light.reflection * fade * reflection[:, :, 3] / 255
        below = patch[dy : dy + length, dx : dx + w]
        below += (reflection[:, :, :3] - below) * reflect[:, :, None]
    for spread, amount in ((0.007, 0.69), (0.024, 0.46)):
        weight = np.exp(-0.5 * ((z + gap - 1) / (w * spread)) ** 2) * edge**0.55
        alpha = Image.new("L", size)
        alpha.paste(Image.fromarray(np.uint8(weight * 255)), (dx, 0))
        occlusion = 1 - (1 - occlusion) * (1 - amount * field(alpha, w * spread * 0.76))
    # 沿边缘淡出。阴影色随台面改变，在白石和深色纸面上不共用棕色贴片。
    col = np.arange(size[0])
    feather = np.clip(np.minimum(col, size[0] - 1 - col) / max(1, w * 0.05), 0, 1)
    feather = feather * np.clip((size[1] - 1 - np.arange(size[1])[:, None]) / (w * 0.04), 0, 1)
    ink = np.asarray(light.ambient, dtype="f") * [0.115, 0.089, 0.085]
    patch += (ink - patch) * (occlusion * feather)[..., None]
    bg.paste(Image.fromarray(np.uint8(patch.clip(0, 255))), (x0, y0))
