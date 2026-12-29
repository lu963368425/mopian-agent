"""Offline rasterizer for the two documented Poly Haven meshes, without a glTF runtime."""

import argparse
import json
from math import cos, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image


def mesh(folder, name):
    doc = json.loads((folder / f"{name}.gltf").read_text())
    binary = (folder / f"{name}.bin").read_bytes()

    def array(i):
        spec = doc["accessors"][i]
        view = doc["bufferViews"][spec["bufferView"]]
        dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[spec["componentType"]]
        return np.frombuffer(
            binary, dtype, view["byteLength"] // np.dtype(dtype).itemsize, view.get("byteOffset", 0)
        ).reshape(spec["count"], -1)

    part = doc["meshes"][0]["primitives"][0]
    pos, uv, norm = (array(part["attributes"][key]) for key in ("POSITION", "TEXCOORD_0", "NORMAL"))
    base = {"board": "wooden_cutting_board", "shrub": "shrub_04"}[name]
    tex = Image.open(folder / f"{base}_diff.jpg").convert("RGBA")
    if name == "shrub":
        tex.putalpha(Image.open(folder / "shrub_04_alpha.jpg").convert("L"))
    return pos, uv, norm, array(part["indices"]).reshape(-1, 3), np.asarray(tex)


def projection(xyz, yaw, elev):
    a, b = radians(yaw), radians(elev)
    x, y, z = xyz.T
    x, z = x * cos(a) - z * sin(a), z * cos(a) + x * sin(a)
    depth = 0.98 - (y * sin(b) + z * cos(b))
    return np.column_stack([x / depth, (z * sin(b) - y * cos(b)) / depth, 1 / depth])


def render(data, yaw, elev, width):
    xyz, uv, norm, indices, tex = data
    pos = projection(xyz, yaw, elev)
    corner = pos[:, :2].min(0)
    scale = 2 * width / np.ptp(pos[:, 0])
    pos[:, :2] = (pos[:, :2] - corner) * scale
    height = int(pos[:, 1].max() / 2) + 2
    target = np.zeros((2 * height, 2 * width, 4), dtype=np.uint8)
    zbuf = np.zeros(target.shape[:2], dtype=np.float32)
    # Interpolate projected normals and texture coordinates with 1/w correction.
    light = 0.68 + 0.49 * np.maximum(0, norm @ np.array([-0.43, 0.83, 0.35]))
    attrs = np.column_stack((uv, light)) * pos[:, 2:3]
    for face in indices:
        tri = pos[face]
        l, t = tri[:, :2].min(0).astype(int)
        r, b = tri[:, :2].max(0).astype(int) + 1
        z = zbuf[t:b, l:r]
        (x0, y0, q0), (x1, y1, q1), (x2, y2, q2) = tri
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-6:
            continue
        yy, xx = np.ogrid[: z.shape[0], : z.shape[1]]
        x = xx + l + 0.5 - x2
        y = yy + t + 0.5 - y2
        u = ((y1 - y2) * x + (x2 - x1) * y) / det
        v = ((y2 - y0) * x + (x0 - x2) * y) / det
        w = 1 - u - v
        q = u * q0 + v * q1 + w * q2
        i, j = np.nonzero((u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6) & (q > z))
        if not i.size:
            continue
        a = np.column_stack((u[i, j], v[i, j], w[i, j])) @ attrs[face] / q[i, j, None]
        tx, ty = np.floor((a[:, :2] % 1) * [tex.shape[1], tex.shape[0]]).astype(int).T
        pixels = tex[ty, tx].copy()
        pixels[:, :3] = np.minimum(255, pixels[:, :3] * a[:, 2:])
        keep = pixels[:, 3] > 128
        z[i[keep], j[keep]] = q[i[keep], j[keep]]
        target[t + i[keep], l + j[keep]] = pixels[keep]
    out = Image.fromarray(target).resize((width, height), Image.Resampling.LANCZOS)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    opts = parser.parse_args()
    opts.dest.mkdir(parents=True, exist_ok=True)
    board = mesh(opts.source, "board")
    for angle in [11, 19]:
        render(board, 6, angle, 1536).save(opts.dest / f"board-{angle}.png")
    render(mesh(opts.source, "shrub"), -3, 19, 1050).save(opts.dest / "sprig.png")


if __name__ == "__main__":
    main()
