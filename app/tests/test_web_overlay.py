import base64
from pathlib import Path

import cv2
import httpx
import numpy as np

from app.api.routes import _encode_overlay_png
from app.core.types import SegmentationResult, SemanticClass
from app.main import create_app
from app.vision.lane_detection import LaneEstimate
from app.vision.traffic_sign import TrafficSignDetection

ROOT = Path(__file__).resolve().parents[2]


def test_overlay_png_preserves_source_dimensions_and_alpha():
    overlay = np.zeros((96, 176, 4), dtype=np.uint8)
    overlay[20:70, 30:140] = (0, 190, 80, 85)
    overlay[40:45, 60:110] = (0, 0, 255, 255)

    encoded = _encode_overlay_png(overlay)
    decoded = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded), dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )

    assert decoded.shape == overlay.shape
    assert np.array_equal(decoded, overlay)


async def test_dashcam_returns_road_mask_and_traffic_boxes():
    mask = np.full((96, 176), SemanticClass.BACKGROUND, dtype=np.uint8)
    mask[48:, :] = SemanticClass.ROAD
    mask[53:68, 20:44] = SemanticClass.CAR
    mask[53:64, 52:58] = SemanticClass.MOTORCYCLE
    mask[20:37, 140:148] = SemanticClass.PERSON
    mask[66:79, 81:99] = SemanticClass.OBSTACLE_GENERIC
    mask[20:35, 77:95] = SemanticClass.OBSTACLE_GENERIC
    lane = LaneEstimate("unknown", markings=(((.4, .5), (.2, .9)),))
    signs = [
        TrafficSignDetection(
            class_id=64,
            label="Dừng lại",
            confidence=0.88,
            box=(110, 18, 22, 22),
        )
    ]

    class FakePipeline:
        model_status = "ready"
        mock = False
        detector = None
        sign_detector = None
        lane_model = None

        async def analyze(self, frame, source_id, session_id):
            assert frame.shape[:2] == mask.shape
            assert source_id == "clip"
            assert session_id == "test-tab"
            segmentation = SegmentationResult(processing_time_ms=12)
            segmentation.set_masks(mask)
            return segmentation, lane, None, signs

    app = create_app()
    app.state.pipeline = FakePipeline()
    ok, png = cv2.imencode(".png", np.zeros((*mask.shape, 3), dtype=np.uint8))
    assert ok
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        page = await client.get("/")
        assert "Orbit Dashcam" in page.text
        assert 'id="fileInput"' in page.text
        assert 'id="signToggle"' in page.text
        assert 'id="signNotice"' in page.text
        assert 'id="signMetric"' in page.text
        script = (ROOT / "app" / "web" / "app.js").read_text(encoding="utf-8-sig")
        assert "/api/dashcam/analyze" in script
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert "dashcam_scene_depth" not in health.json()
        response = await client.post(
            "/api/dashcam/analyze?source_id=clip",
            headers={"X-Navigation-Session": "test-tab"},
            files={"file": ("frame.png", png.tobytes(), "image/png")},
        )

    data = response.raise_for_status().json()
    assert "scene_depth" not in data
    assert data["inference_ms"] >= 0
    assert data["road_fraction"] == float((mask == SemanticClass.ROAD).mean())
    assert data["objects"] == [
        {"kind": "vehicle", "box": [20, 53, 24, 15]},
        {"kind": "two_wheeler", "box": [52, 53, 6, 11]},
        {"kind": "person", "box": [140, 20, 8, 17]},
        {"kind": "obstacle", "box": [81, 66, 18, 13]},
    ]
    assert data["focus_index"] == 3
    assert data["traffic_signs"] == [
        {
            "class_id": 64,
            "label": "Dừng lại",
            "confidence": 0.88,
            "box": [110, 18, 22, 22],
        }
    ]
    assert data["ego_lane"]["position"] == "unknown"
    assert data["ego_lane"]["markings"] == [[[.4, .5], [.2, .9]]]
    png = np.frombuffer(base64.b64decode(data["road_overlay"]), dtype=np.uint8)
    overlay = cv2.imdecode(png, cv2.IMREAD_UNCHANGED)
    assert np.array_equal(overlay[:, :, 3] > 0, mask == SemanticClass.ROAD)
    assert 0 < overlay[48, 75, 3] < overlay[52, 75, 3] < overlay[90, 75, 3] < 64
