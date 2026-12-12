"""Orbit Dashcam FastAPI application."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import PROJECT_ROOT, get_config, load_config
from app.core.errors import InferenceQueueFullError
from app.core.logger import get_logger, setup_logging
from app.core.metrics import metrics
from app.vision.depth import DepthAnythingV2Model
from app.vision.lane_detection import detect_ego_lane, selected_lane_model
from app.vision.segmentation import create_segmentation_model
from app.vision.traffic import TrafficDetector
from app.vision.traffic_sign import TrafficSignDetector

WEB_DIR = Path(__file__).resolve().parent / "web"
TRAFFIC_PATH = PROJECT_ROOT / "models" / "pekingu-rtdetrv2-s"


@dataclass
class VideoSession:
    source_id: str | None
    accessed_at: float
    segmentation_state: dict | None = None
    frame_index: int = 0
    frame_shape: tuple[int, int] | None = None
    last_segmentation: Any = None
    last_lane: Any = None
    last_boxes: Any = None
    last_signs: list = field(default_factory=list)


class DashcamPipeline:
    def __init__(self):
        self.config = get_config()
        self.segmentation = create_segmentation_model()
        self.mock = self.config.models.segmentation.type == "mock"
        self.model_status = "loading"
        self.lane_model: str | None = None
        self.detector: TrafficDetector | None = None
        self.sign_detector: TrafficSignDetector | None = None
        self.depth: DepthAnythingV2Model | None = None
        self.pending = 0
        self.sessions: OrderedDict[str, VideoSession] = OrderedDict()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orbit-vision")
        self.lane_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orbit-lane")

    def load(self) -> None:
        self.segmentation.load()
        if not self.mock:
            self.lane_model = selected_lane_model()
            device = self.config.models.segmentation.device
            traffic_cfg = self.config.models.traffic
            if traffic_cfg.enabled:
                traffic_path = PROJECT_ROOT / traffic_cfg.weights_path
                if traffic_path.is_file():
                    self.detector = TrafficDetector(
                        traffic_path,
                        traffic_cfg.device,
                        imgsz=traffic_cfg.imgsz,
                        conf=traffic_cfg.conf_threshold,
                    )
                elif (TRAFFIC_PATH / "model.safetensors").is_file():
                    self.detector = TrafficDetector(TRAFFIC_PATH, device)
            sign_cfg = self.config.models.traffic_sign
            sign_weights = PROJECT_ROOT / sign_cfg.weights_path
            if sign_cfg.enabled and sign_weights.is_file():
                sign_labels = (
                    PROJECT_ROOT / sign_cfg.labels_path if sign_cfg.labels_path else None
                )
                self.sign_detector = TrafficSignDetector(
                    weights_path=sign_weights,
                    labels_path=sign_labels,
                    device=sign_cfg.device,
                    imgsz=sign_cfg.imgsz,
                    conf=sign_cfg.conf_threshold,
                    iou=sign_cfg.iou_threshold,
                )
            depth = self.config.models.depth
            depth_path = PROJECT_ROOT / depth.weights_path
            if depth.enabled and (depth_path / "model.safetensors").is_file():
                self.depth = DepthAnythingV2Model(depth_path, depth.device)

        width = self.config.frame_processing.web_analysis_max_width
        for height in dict.fromkeys((round(width * 9 / 16), round(width * 3 / 4))):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            self._predict(frame, VideoSession(None, 0))

    def _session(self, key: str, source_id: str | None) -> VideoSession:
        config = self.config.api
        now = time.monotonic()
        while self.sessions:
            oldest = next(iter(self.sessions.values()))
            if now - oldest.accessed_at <= config.navigation_session_ttl_seconds:
                break
            self.sessions.popitem(last=False)
            metrics.record_session_eviction()
        session = self.sessions.pop(key, None)
        if session is None or source_id != session.source_id:
            session = VideoSession(source_id, now)
        session.accessed_at = now
        self.sessions[key] = session
        if len(self.sessions) > config.max_navigation_sessions:
            self.sessions.popitem(last=False)
            metrics.record_session_eviction()
        metrics.set_active_sessions(len(self.sessions))
        return session

    def _predict(self, frame: np.ndarray, session: VideoSession):
        shape = frame.shape[:2]
        cold = (
            self.mock
            or session.frame_shape != shape
            or session.last_segmentation is None
        )
        if cold:
            lane = self.lane_worker.submit(detect_ego_lane, frame, self.lane_model)
            try:
                self.segmentation.restore_temporal_state(session.segmentation_state)
                segmentation = self.segmentation.predict(frame)
                session.segmentation_state = self.segmentation.capture_temporal_state()
                boxes = self.detector.detect(frame) if self.detector else None
                signs = self.sign_detector.detect(frame) if self.sign_detector else []
                inverse_depth = self.depth.predict_inverse_depth(frame) if self.depth else None
            finally:
                lane_result = lane.result()
            session.frame_shape = shape
            session.frame_index = 1
            session.last_segmentation = segmentation
            session.last_lane = lane_result
            session.last_boxes = boxes
            session.last_signs = signs
            return segmentation, lane_result, inverse_depth, boxes, signs

        phase = session.frame_index % 3
        session.frame_index += 1
        inverse_depth = None
        if phase == 0:
            session.last_boxes = self.detector.detect(frame) if self.detector else None
            session.last_signs = self.sign_detector.detect(frame) if self.sign_detector else []
        elif phase == 1:
            self.segmentation.restore_temporal_state(session.segmentation_state)
            session.last_segmentation = self.segmentation.predict(frame)
            session.segmentation_state = self.segmentation.capture_temporal_state()
            session.last_signs = self.sign_detector.detect(frame) if self.sign_detector else []
            if self.depth:
                inverse_depth = self.depth.predict_inverse_depth(frame)
        else:
            lane = self.lane_worker.submit(detect_ego_lane, frame, self.lane_model)
            try:
                session.last_boxes = self.detector.detect(frame) if self.detector else None
            finally:
                session.last_lane = lane.result()
        return (
            session.last_segmentation,
            session.last_lane,
            inverse_depth,
            session.last_boxes,
            session.last_signs,
        )

    def _complete(self, work: asyncio.Future) -> None:
        self.pending -= 1
        metrics.set_pending_analyses(self.pending)
        if not work.cancelled() and work.exception() is not None:
            metrics.record_analysis_failure()

    async def analyze(self, frame: np.ndarray, source_id: str | None, session_id: str):
        if self.pending >= self.config.api.max_pending_analyses:
            metrics.record_queue_rejection()
            raise InferenceQueueFullError("Realtime inference is busy; submit the latest frame again")
        self.pending += 1
        metrics.set_pending_analyses(self.pending)

        def run():
            return self._predict(frame, self._session(session_id, source_id))

        work = asyncio.get_running_loop().run_in_executor(self.worker, run)
        work.add_done_callback(self._complete)
        return await asyncio.shield(work)

    def shutdown(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.lane_worker.shutdown(wait=True, cancel_futures=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    setup_logging()
    logger = get_logger("orbit")
    if os.getenv("USE_MOCK_SEGMENTATION", "").lower() in {"1", "true", "yes"}:
        config.models.segmentation.type = "mock"
    pipeline = DashcamPipeline()
    app.state.pipeline = pipeline

    async def load_models():
        try:
            await asyncio.get_running_loop().run_in_executor(pipeline.worker, pipeline.load)
        except Exception:
            pipeline.model_status = "error"
            logger.exception("Failed to load Orbit Dashcam models")
        else:
            pipeline.model_status = "ready"
            logger.info("Orbit Dashcam ready", lane_model=pipeline.lane_model)

    loading = asyncio.create_task(load_models())
    try:
        yield
    finally:
        loading.cancel()
        await asyncio.to_thread(pipeline.shutdown)
        app.state.pipeline = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Orbit Dashcam",
        description="Dashcam video analysis with road, lane, and traffic overlays",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    request_logger = get_logger("http")

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        request_id = (
            request.headers.get("x-request-id", "").strip()[:128]
            or uuid.uuid4().hex
        )
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - started) * 1000
            metrics.record_http(500, elapsed_ms)
            request_logger.exception(
                "HTTP request failed",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                duration_ms=round(elapsed_ms, 3),
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        metrics.record_http(response.status_code, elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data: blob:; "
            "media-src 'self' blob:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        response.headers["Permissions-Policy"] = (
            "camera=(self), microphone=(), geolocation=()"
        )
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    app.include_router(router, prefix="/api")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    async def web_app():
        return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    config = get_config()
    uvicorn.run(
        "app.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=config.server.debug,
    )
