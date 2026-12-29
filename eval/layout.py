"""Complement pixel QA with layout and source-resolution diagnostics for final JPEGs."""

import numpy as np
from PIL import Image

from app.domain.design.models import SIZE

SIMILAR = 0.55
LARGE = 4.0


def structure(path):
    """Spatial edge energy without dependence on the palette or absolute contrast."""
    with Image.open(path) as img:
        img.draft("L", (256, 256))
        gray = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
    horizontal = np.diff(gray, axis=1, append=gray[:, -1:])
    vertical = np.diff(gray, axis=0, append=gray[-1:, :])
    edges = np.hypot(horizontal, vertical).clip(0, 56)
    grid = edges.reshape(8, 32, 8, 32).mean(axis=(1, 3)).reshape(-1)
    grid -= grid.mean()
    return grid / max(float(np.linalg.norm(grid)), 1e-6)


def diagnose(folder, query, pixel):
    with Image.open(query) as original:
        long_side = max(original.size)
    ratio = pixel["white_extent"] * SIZE / long_side
    correlation = float(structure(folder / "feature.jpg") @ structure(folder / "detail.jpg"))
    return {
        "layout_similarity": round(max(-1.0, min(1.0, correlation)), 5),
        "enlargement": round(ratio, 3),
    }
