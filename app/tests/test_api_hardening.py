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


def test_pipeline_interleaves_models_after_cold_frame(monkeypatch):
    import app.main as main_mod

    calls = {"seg": 0, "lane": 0, "det": 0, "sign": 0}

    class FakeSeg:
        def restore_temporal_state(self, state): pass
        def capture_temporal_state(self): return {"ok": True}
        def predict(self, frame):
            calls["seg"] += 1
            return f"seg-{calls['seg']}"

    class FakeDet:
        def detect(self, frame):
            calls["det"] += 1
            return [("vehicle", (1, 2, 3, 4))]

    class FakeSign:
        def detect(self, frame):
            calls["sign"] += 1
            return ["sign"]

    monkeypatch.setattr(main_mod, "detect_ego_lane", lambda f, m: calls.__setitem__("lane", calls["lane"] + 1) or f"lane-{calls['lane']}")

    pipeline = DashcamPipeline()
    try:
        pipeline.mock = False
        pipeline.lane_model = "clrnet"
        pipeline.segmentation = FakeSeg()
        pipeline.detector = FakeDet()
        pipeline.sign_detector = FakeSign()
        frame = np.zeros((32, 64, 3), dtype=np.uint8)

        s1 = pipeline._session("tab", "src-1")
        out0 = pipeline._predict(frame, s1)
        assert calls == {"seg": 1, "lane": 1, "det": 1, "sign": 1}
        assert out0[0] == "seg-1" and out0[1] == "lane-1"

        # phase 1: seg + sign
        out1 = pipeline._predict(frame, s1)
        assert calls == {"seg": 2, "lane": 1, "det": 1, "sign": 2}
        assert out1[0] == "seg-2" and out1[1] == "lane-1"

        # phase 2: lane + det
        out2 = pipeline._predict(frame, s1)
        assert calls == {"seg": 2, "lane": 2, "det": 2, "sign": 2}
        assert out2[0] == "seg-2" and out2[1] == "lane-2"

        # phase 0: det + sign
        out3 = pipeline._predict(frame, s1)
        assert calls == {"seg": 2, "lane": 2, "det": 3, "sign": 3}
        assert out3[0] == "seg-2" and out3[1] == "lane-2"

        # source change resets session so cold frame runs all models again
        s2 = pipeline._session("tab", "src-2")
        pipeline._predict(frame, s2)
        assert calls == {"seg": 3, "lane": 3, "det": 4, "sign": 4}
    finally:
        pipeline.shutdown()
