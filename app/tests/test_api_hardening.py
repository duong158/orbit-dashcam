from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from app.api import routes
from app.core.errors import InferenceQueueFullError
from app.main import DashcamPipeline


def test_image_byte_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(routes.get_config().api, "max_image_bytes", 8)
    with pytest.raises(HTTPException) as error:
        routes._decode_image_bytes(b"more than eight bytes")
    assert error.value.status_code == 413


def test_decoded_image_pixel_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(routes.get_config().api, "max_image_pixels", 100)
    encoded, buffer = cv2.imencode(
        ".png",
        np.zeros((20, 20, 3), dtype=np.uint8),
    )
    assert encoded

    with pytest.raises(HTTPException) as error:
        routes._decode_image_bytes(buffer.tobytes())

    assert error.value.status_code == 413


async def test_inference_admission_rejects_stale_concurrent_work():
    pipeline = object.__new__(DashcamPipeline)
    pipeline.config = SimpleNamespace(api=SimpleNamespace(max_pending_analyses=1))
    pipeline.pending = 1
    with pytest.raises(InferenceQueueFullError):
        await pipeline.analyze(np.zeros((8, 8, 3), dtype=np.uint8), "source", "session")


def test_video_history_is_isolated_and_reset_on_source_change():
    pipeline = DashcamPipeline()
    try:
        first = pipeline._session("tab-1", "video-1")
        first.segmentation_state = {"mask": "old"}
        assert pipeline._session("tab-1", "video-1") is first
        assert pipeline._session("tab-2", "video-1").segmentation_state is None
        assert pipeline._session("tab-1", "video-2").segmentation_state is None
    finally:
        pipeline.shutdown()
