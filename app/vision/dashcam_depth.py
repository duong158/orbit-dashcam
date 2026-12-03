"""Compact monocular depth data for the dashcam inset."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SceneDepth:
    rows: list[float]
    objects: list[float | None]


def build_scene_depth(
    inverse_depth: np.ndarray,
    road: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> SceneDepth | None:
    """Normalize relative depth against visible road and sample inside boxes."""
    if inverse_depth.shape != road.shape:
        return None
    valid_road = road & np.isfinite(inverse_depth)
    values = inverse_depth[valid_road]
    if values.size < 128:
        return None
    far, near = np.percentile(values, [8, 94])
    span = near - far
    if span < 1e-4:
        return None

    def normalize(value: float) -> float:
        return float(np.clip((value - far) / span, 0, 1))

    height, width = road.shape
    anchors = np.linspace(0, 1, 25)
    observed_rows = [0.0]
    observed_depths = [0.0]
    for row in anchors[1:-1]:
        y = round(row * (height - 1))
        top, bottom = max(0, y - 4), min(height, y + 5)
        stripe = inverse_depth[top:bottom][valid_road[top:bottom]]
        if stripe.size >= 24:
            observed_rows.append(float(row))
            observed_depths.append(normalize(float(np.median(stripe))))
    if len(observed_rows) < 4:
        return None
    observed_rows.append(1.0)
    observed_depths.append(1.0)
    rows = np.interp(anchors, observed_rows, np.maximum.accumulate(observed_depths))

    objects = []
    for x, y, w, h in boxes:
        left, right = max(0, x + w // 4), min(width, x + w - w // 4)
        top, bottom = max(0, y + h // 3), min(height, y + round(.85 * h))
        core = inverse_depth[top:bottom, left:right]
        finite = core[np.isfinite(core)]
        objects.append(normalize(float(np.median(finite))) if finite.size >= 8 else None)
    return SceneDepth(rows.round(4).tolist(), objects)
