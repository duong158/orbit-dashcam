"""HTTP endpoints for the Orbit Dashcam web player."""

from __future__ import annotations

import base64
from time import perf_counter
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_config
from app.core.errors import InferenceQueueFullError
from app.core.metrics import metrics
from app.core.types import SemanticClass
from app.vision.dashcam_depth import SceneDepth, build_scene_depth
from app.vision.lane_detection import LaneEstimate
from app.vision.traffic_sign import TrafficSignDetection

router = APIRouter()
_UPLOAD_CHUNK_BYTES = 64 * 1024
_ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.get("/health")
async def health_check(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    config = get_config().frame_processing
    status = pipeline.model_status if pipeline else "loading"
    return {
        "status": {"ready": "ok", "loading": "initializing", "error": "error"}[status],
        "model_status": status,
        "models_loaded": status == "ready",
        "app_mode": "demo" if pipeline and pipeline.mock else "real",
        "segmentation_model": "mock" if pipeline and pipeline.mock else "segformer",
        "dashcam_detector": (
            getattr(pipeline.detector, "model_name", "rtdetr-v2-s")
            if pipeline and pipeline.detector
            else None
        ),
        "dashcam_traffic_sign_detector": (
            "yolo11-vn-traffic-sign"
            if pipeline and getattr(pipeline, "sign_detector", None)
            else None
        ),
        "dashcam_scene_depth": "depth-anything-v2-small" if pipeline and pipeline.depth else None,
        "dashcam_lane_model": pipeline.lane_model if pipeline else None,
        "web_analysis_max_width": config.web_analysis_max_width,
        "web_jpeg_quality": config.web_jpeg_quality,
    }


@router.get("/metrics")
async def get_metrics():
    return metrics.snapshot()


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    config = get_config().api
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image payload")
    if len(image_bytes) > config.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image payload is too large")
    try:
        frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        frame = None
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    height, width = frame.shape[:2]
    if height * width > config.max_image_pixels:
        raise HTTPException(status_code=413, detail="Decoded image dimensions are too large")
    return frame


async def _read_upload_bytes(file: UploadFile) -> bytes:
    max_bytes = get_config().api.max_image_bytes
    payload = bytearray()
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        if len(payload) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Image payload is too large",
            )
        payload.extend(chunk)
    return bytes(payload)



async def _read_image_upload(request: Request, file: UploadFile) -> np.ndarray:
    content_type = (file.content_type or "").lower()
    if content_type not in _ALLOWED_IMAGE_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image content type",
        )
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except ValueError:
            declared_length = 0
        if (
            declared_length
            > get_config().api.max_image_bytes + _UPLOAD_CHUNK_BYTES
        ):
            raise HTTPException(
                status_code=413,
                detail="Image payload is too large",
            )
    return _decode_image_bytes(await _read_upload_bytes(file))


def _encode_overlay_png(overlay: np.ndarray) -> str:
    """Encode a transparent BGRA overlay without flattening it onto a frame."""
    if overlay.ndim != 3 or overlay.shape[2] != 4:
        raise ValueError("Overlay must be a BGRA image")
    encoded, buffer = cv2.imencode(
        ".png",
        overlay,
        [cv2.IMWRITE_PNG_COMPRESSION, 1],
    )
    if not encoded:
        raise RuntimeError("Failed to encode overlay PNG")
    return base64.b64encode(buffer).decode("utf-8")


class DashcamObject(BaseModel):
    kind: Literal["vehicle", "two_wheeler", "person", "obstacle"]
    box: tuple[int, int, int, int]


class DashcamFrame(BaseModel):
    width: int
    height: int
    road_fraction: float
    road_overlay: str
    objects: list[DashcamObject]
    traffic_signs: list[TrafficSignDetection] = Field(default_factory=list)
    focus_index: int | None = None
    ego_lane: LaneEstimate | None = None
    scene_depth: SceneDepth | None = None
    inference_ms: float


def _dashcam_road_contact(road: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    height, width = road.shape
    x, y, box_width, box_height = box
    foot = y + box_height
    center = x + box_width / 2
    if not (width * 0.30 <= center <= width * 0.70 and height * 0.40 <= foot < height):
        return False

    depth = max(3, round(height * 0.025))
    ground = road[foot:foot + depth, x:x + box_width]
    return bool(ground.mean() >= 0.4)


@router.post("/dashcam/analyze", response_model=DashcamFrame)
async def analyze_dashcam(
    request: Request,
    file: UploadFile = File(...),
    source_id: Annotated[str | None, Query(max_length=64)] = None,
) -> DashcamFrame:
    """Identify surfaces and traffic in one dashcam frame."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if not pipeline or pipeline.model_status != "ready":
        raise HTTPException(status_code=503, detail="Vision models are not ready")
    frame = await _read_image_upload(request, file)
    session = request.headers.get("X-Navigation-Session", "default")[:128]
    started = perf_counter()
    try:
        segmentation, lane, inverse_depth, detected, *extra = await pipeline.analyze(
            frame, source_id, session
        )
    except InferenceQueueFullError as error:
        raise HTTPException(
            status_code=429, detail=str(error), headers={"Retry-After": "1"},
        ) from error
    traffic_signs = extra[0] if extra else []

    mask = segmentation.get_class_mask()
    if mask is None:
        raise HTTPException(status_code=503, detail="Segmentation mask unavailable")

    height, width = mask.shape
    road = mask == SemanticClass.ROAD
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[road, :3] = (219, 171, 67)
    softened = cv2.GaussianBlur(road.astype(np.float32), (5, 5), 1)
    opacity = np.linspace(16, 56, height, dtype=np.float32)[:, None]
    overlay[:, :, 3] = (softened * opacity * road).astype(np.uint8)
    minimum_area = max(6, round(height * width * 0.00015))
    objects = []
    for semantic_class, kind in (
        (SemanticClass.CAR, "vehicle"),
        (SemanticClass.MOTORCYCLE, "two_wheeler"),
        (SemanticClass.PERSON, "person"),
        (SemanticClass.OBSTACLE_GENERIC, "obstacle"),
    ):
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            (mask == semantic_class).astype(np.uint8), connectivity=8,
        )
        for x, y, box_width, box_height, area in stats[1:]:
            if area < minimum_area or min(box_width, box_height) < 3:
                continue
            box = (int(x), int(y), int(box_width), int(box_height))
            if kind == "obstacle" and not _dashcam_road_contact(road, box):
                continue
            objects.append(DashcamObject(kind=kind, box=box))

    if detected is not None:
        obstacles = [obj for obj in objects if obj.kind == "obstacle"]
        objects = [DashcamObject(kind=kind, box=box) for kind, box in detected] + obstacles

    # Prioritize the detection lowest in the central road area, in image coordinates.
    focus_index = max(
        (index for index, obj in enumerate(objects) if _dashcam_road_contact(road, obj.box)),
        key=lambda index: objects[index].box[1] + objects[index].box[3],
        default=None,
    )

    scene_depth = build_scene_depth(inverse_depth, road, [obj.box for obj in objects]) if inverse_depth is not None else None
    inference_ms = (perf_counter() - started) * 1000
    metrics.record_analysis(latency_ms=inference_ms)
    return DashcamFrame(
        width=width, height=height, road_fraction=float(road.mean()),
        road_overlay=_encode_overlay_png(overlay), objects=objects,
        traffic_signs=traffic_signs,
        focus_index=focus_index, ego_lane=lane, scene_depth=scene_depth,
        inference_ms=inference_ms,
    )
