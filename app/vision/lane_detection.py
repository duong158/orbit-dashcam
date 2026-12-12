"""Estimate the boundaries of the camera's current lane from UFLD row anchors."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import log
from os import cpu_count, getenv
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


LaneLine = tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class LaneEstimate:
    position: Literal["unknown", "center", "left", "right"]
    left: LaneLine = ()
    right: LaneLine = ()
    hold_allowed: bool = False
    markings: tuple[LaneLine, ...] = ()


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "ufld-culane" / "culane_18.onnx"
CLRNET_PATH = MODEL_PATH.parents[1] / "clrnet-culane" / "culane_dla34.onnx"
CLRNET_TUSIMPLE_PATH = MODEL_PATH.parents[1] / "clrnet-tusimple" / "clrnet_tusimple_r18.onnx"
CLRNET_CROP = 270 / 590
ROW_ANCHORS = np.asarray([121, 131, 141, 150, 160, 170, 180, 189, 199, 209, 219,
                          228, 238, 248, 258, 267, 277, 287], dtype=np.float32) / 288
MEAN = np.asarray([.485, .456, .406], dtype=np.float32)
STD = np.asarray([.229, .224, .225], dtype=np.float32)


def selected_lane_model() -> str | None:
    requested = getenv("ORBIT_LANE_MODEL", "auto").lower()
    if requested not in {"auto", "clrnet", "clrnet-tusimple", "ufld"}:
        raise ValueError("ORBIT_LANE_MODEL must be auto, clrnet, clrnet-tusimple, or ufld")
    if requested == "clrnet-tusimple" and CLRNET_TUSIMPLE_PATH.is_file():
        return requested
    if requested in {"auto", "clrnet"} and CLRNET_PATH.is_file():
        return "clrnet"
    if requested in {"auto", "ufld"} and MODEL_PATH.is_file():
        return "ufld"
    if requested != "auto":
        raise FileNotFoundError(f"Missing local {requested} lane checkpoint")
    return None


def decode_ego_lane(logits: np.ndarray) -> LaneEstimate:
    # CULane UFLD: 200 horizontal bins, then the no-line bin; lanes 1 and 2 flank the camera.
    if logits.shape != (1, 201, len(ROW_ANCHORS), 4):
        raise ValueError(f"Unexpected UFLD output shape {logits.shape}")
    scores = logits[0, :, :, 1:3]
    peaks = scores.argmax(axis=0)
    absent_score = scores[-1]
    peak_score = np.take_along_axis(scores, peaks[None], axis=0)[0]
    valid = np.all((peaks < 200) & ((peak_score - absent_score) >= .5), axis=1)
    rows = np.flatnonzero(valid)
    if len(rows) < 5:
        return LaneEstimate("unknown", hold_allowed=True)

    y = ROW_ANCHORS[rows]
    columns = []
    for side in range(2):
        positions = []
        for row in rows:
            peak = peaks[row, side]
            cells = np.arange(max(0, peak - 2), min(200, peak + 3))
            weights = np.exp(scores[cells, row, side] - peak_score[row, side])
            positions.append(float((np.average(cells, weights=weights) + .5) / 200))
        columns.append(positions)
    points = np.asarray(columns).T

    # Skip an isolated anchor only if the surrounding observations agree.
    jump = np.max(np.abs(np.diff(points, axis=0)), axis=1) > 1.7 * np.diff(y)
    bridge = np.max(np.abs(points[2:] - points[:-2]), axis=1) <= 1.7 * (y[2:] - y[:-2])
    keep = np.ones(len(rows), dtype=bool)
    keep[1:-1] = ~(jump[:-1] & jump[1:] & bridge & (rows[2:] - rows[:-2] <= 2))
    rows, y, points = rows[keep], y[keep], points[keep]

    # Use a continuous observed section near the camera; never bridge competing tracks.
    jump = np.max(np.abs(np.diff(points, axis=0)), axis=1) > 1.7 * np.diff(y)
    breaks = jump | (np.diff(rows) > 2)
    runs = np.split(np.arange(len(rows)), np.flatnonzero(breaks) + 1)
    candidates = [run for run in runs if len(run) >= 5 and y[run[-1]] >= .83
                  and y[run[-1]] - y[run[0]] >= (.16 if jump.any() else .13)]
    if not candidates:
        return LaneEstimate("unknown", hold_allowed=not bool(jump.any()))
    nearest = max(candidates, key=lambda run: (y[run[-1]], len(run)))
    y = y[nearest]
    left, right = points[nearest].T
    slopes = np.diff(points[nearest], axis=0) / np.diff(y)[:, None]
    if np.any(np.abs(np.diff(slopes, axis=0)) > 1.15):
        return LaneEstimate("unknown", hold_allowed=True)

    reference = min(.91, float(y[-1]))
    lo, hi = np.interp(reference, y, left), np.interp(reference, y, right)
    if np.any(right - left < .014) or not (.14 <= hi - lo <= .86) or not lo < .5 < hi:
        return LaneEstimate("unknown")

    relative = (.5 - lo) / (hi - lo)
    position = "left" if relative < .30 else "right" if relative > .70 else "center"
    return LaneEstimate(position, tuple(zip(left.tolist(), y.tolist())), tuple(zip(right.tolist(), y.tolist())))


@lru_cache(maxsize=2)
def _load_session(path=MODEL_PATH):
    if not path.is_file():
        return None
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(6, cpu_count() or 1)
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.log_severity_level = 3
    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def _clrnet_sample_range(prediction: np.ndarray) -> tuple[int, int]:
    start = int(np.clip(round(float(prediction[2]) * 71), 0, 71))
    span = int(np.clip(round(float(prediction[5]) * 71), 0, 72))
    end = min(start + span, 72)
    xs = prediction[6:]
    while start > 0 and 0 <= xs[start - 1] <= 1:
        start -= 1
    return start, end


def _clrnet_markings(logits: np.ndarray, crop: float) -> tuple[LaneLine, ...]:
    predictions = logits[0]
    scores = predictions[:, 1] - predictions[:, 0]
    # A two-class softmax confidence of .4 is equivalent to this logit margin.
    minimum_score = log(.4 / .6)
    order = np.argsort(-scores, kind="stable")
    ys = np.linspace(1, crop, 72)
    selected = []
    lines = []
    for index in order:
        if scores[index] < minimum_score:
            break
        prediction = predictions[index]
        if not np.isfinite(prediction).all():
            continue
        start, end = _clrnet_sample_range(prediction)
        xs = np.full(72, np.nan)
        sample = prediction[6 + start:6 + end]
        xs[start:end] = np.where((0 <= sample) & (sample <= 1), sample, np.nan)
        valid = np.isfinite(xs)
        if valid.sum() < 2:
            continue
        for other in selected:
            overlap = valid & np.isfinite(other)
            if overlap.any() and np.mean(np.abs(xs[overlap] - other[overlap])) < 50 / 1279:
                break
        else:
            selected.append(xs)
            lines.append(tuple(zip(xs[valid][::-1].tolist(), ys[valid][::-1].tolist())))
            if len(lines) == 5:
                break
    return tuple(lines)


def decode_clrnet_ego_lane(logits: np.ndarray, crop: float) -> LaneEstimate:
    """Select the nearest detected marking on each side of the camera center."""
    if logits.shape != (1, 192, 78):
        raise ValueError(f"Unexpected CLRNet output shape {logits.shape}")
    predictions = logits[0]
    score = predictions[:, 1] - predictions[:, 0]
    rows = np.arange(72)
    ys = 1 - (1 - crop) * rows / 71
    # Sample both markings at the same depth before deciding which lane contains the camera.
    reference = np.argmin(np.abs(ys - .91))
    boundaries = {}
    for index in np.argsort(score)[::-1]:
        if score[index] < 0:
            break
        prediction = predictions[index]
        if not np.isfinite(prediction).all():
            continue
        start, end = _clrnet_sample_range(prediction)
        xs = prediction[6:]
        valid = (xs >= 0) & (xs <= 1)
        valid &= (rows >= start) & (rows < end)
        if not valid[reference]:
            continue
        gaps = np.flatnonzero(~valid)
        lo = max((row + 1 for row in gaps if row < reference), default=0)
        hi = min((row for row in gaps if row > reference), default=72)
        if ys[lo] - ys[hi - 1] < .13:
            continue
        distance = abs(float(xs[reference]) - .5)
        side = "left" if xs[reference] < .5 else "right"
        # Ignore lower-confidence duplicates of the same marking.
        if side in boundaries and distance + .06 >= boundaries[side][0]:
            continue
        boundaries[side] = (distance, xs, lo, hi)

    if len(boundaries) != 2:
        return LaneEstimate("unknown", hold_allowed=True)
    _, left, left_start, left_end = boundaries["left"]
    _, right, right_start, right_end = boundaries["right"]
    shared = rows[max(left_start, right_start):min(left_end, right_end)][::-1]
    width = right[reference] - left[reference]
    if len(shared) < 5 or not .14 <= width <= .86 or np.any(right[shared] - left[shared] < .014):
        return LaneEstimate("unknown")
    relative = (.5 - left[reference]) / width
    position = "left" if relative < .30 else "right" if relative > .70 else "center"
    return LaneEstimate(position, tuple(zip(left[shared].tolist(), ys[shared].tolist())),
                        tuple(zip(right[shared].tolist(), ys[shared].tolist())))


def _marking_contrast(frame: np.ndarray) -> np.ndarray:
    image = cv2.resize(frame, (480, 270))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))


def _has_interior_marking(contrast: np.ndarray, lane: LaneEstimate) -> bool:
    """Reject a pair that encloses another extended bright marking."""
    left, right = np.asarray(lane.left), np.asarray(lane.right)
    bottom = int(left[-1, 1] * 270)
    top = int(max(.70, left[0, 1]) * 270)
    if bottom - top < 22:
        return False
    lines = cv2.HoughLinesP(cv2.inRange(contrast[top:bottom], 14, 255), 1, np.pi / 180, 15,
                           minLineLength=17, maxLineGap=12)
    if lines is None:
        return False
    for x1, y1, x2, y2 in lines[:, 0]:
        ys = (np.array([y1, y2]) + top) / 270
        if abs(y2 - y1) < 17:
            continue
        xs = np.array([x1, x2]) / 480
        left_x = np.interp(ys, left[:, 1], left[:, 0])
        right_x = np.interp(ys, right[:, 1], right[:, 0])
        relative = (xs - left_x) / (right_x - left_x)
        if np.all((relative > .20) & (relative < .80)):
            return True
    return False


def _supports_boundaries(contrast: np.ndarray, lane: LaneEstimate) -> bool:
    height, width = contrast.shape
    for line in (lane.left, lane.right):
        x, y = np.asarray(line).T
        rows = np.arange(round(max(.66, y[0]) * height), round(min(.94, y[-1]) * height))
        columns = np.rint(np.interp(rows / height, y, x) * width).astype(int)
        strip = np.clip(columns[:, None] + np.arange(-5, 6), 0, width - 1)
        scores = contrast[rows[:, None], strip].max(axis=1)
        if not len(scores) or scores.max() < 40 or np.mean(scores >= 15) < .15:
            return False
    return True


def detect_ego_lane(frame: np.ndarray, model: str | None) -> LaneEstimate | None:
    """Return None when there is no local checkpoint, or unknown with insufficient evidence."""
    if model is None:
        return None
    use_clrnet = model in {"clrnet", "clrnet-tusimple"}
    model_path = {
        "clrnet": CLRNET_PATH,
        "clrnet-tusimple": CLRNET_TUSIMPLE_PATH,
    }.get(model, MODEL_PATH)
    session = _load_session(model_path)
    if session is None:
        return None
    height, width = frame.shape[:2]
    if width < 1.2 * height:
        return LaneEstimate("unknown")
    markings = ()
    if use_clrnet:
        crop = round(height * CLRNET_CROP)
        interpolation = cv2.INTER_CUBIC if model == "clrnet-tusimple" else cv2.INTER_LINEAR
        image = cv2.resize(frame[crop:], (800, 320), interpolation=interpolation)
        normalized = image.astype(np.float32) / 255
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        logits = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        lane = decode_clrnet_ego_lane(logits, crop / height)
        markings = _clrnet_markings(logits, crop / height)
    else:
        image = cv2.cvtColor(cv2.resize(frame, (800, 288)), cv2.COLOR_BGR2RGB)
        normalized = (image.astype(np.float32) / 255 - MEAN) / STD
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        logits = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        lane = decode_ego_lane(logits)
    if not lane.left:
        return replace(lane, markings=markings)
    contrast = _marking_contrast(frame)
    if _has_interior_marking(contrast, lane):
        return LaneEstimate("unknown", markings=markings)
    if not _supports_boundaries(contrast, lane):
        return LaneEstimate("unknown", hold_allowed=True, markings=markings)
    return replace(lane, markings=markings)
