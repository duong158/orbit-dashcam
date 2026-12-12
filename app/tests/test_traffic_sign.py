import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.vision.traffic_sign import TrafficSignDetector, load_vietnamese_labels


class _FakeTensor:
    def __init__(self, data: np.ndarray):
        self._data = data

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._data


def test_load_vietnamese_labels_reads_utf8_sig_csv(tmp_path: Path):
    csv_path = tmp_path / "classid.csv"
    csv_path.write_text(
        "\ufeffID,classes-en,classes-vn,Count\n"
        "0,No Entry,Cấm đi ngược chiều,10\n"
        "64,Stop, Dừng lại ,5\n",
        encoding="utf-8",
    )

    labels = load_vietnamese_labels(csv_path, fallback={0: "No Entry"})
    assert labels == {0: "Cấm đi ngược chiều", 64: "Dừng lại"}


def test_load_vietnamese_labels_falls_back_when_missing(tmp_path: Path):
    labels = load_vietnamese_labels(tmp_path / "missing.csv", fallback={2: "Speed limit"})
    assert labels == {2: "Speed limit"}


def test_traffic_sign_detector_converts_clips_and_sorts(monkeypatch, tmp_path: Path):
    csv_path = tmp_path / "classid.csv"
    csv_path.write_text(
        "ID,classes-en,classes-vn,Count\n"
        "0,No Entry,Cấm đi ngược chiều,10\n"
        "64,Stop,Dừng lại,5\n",
        encoding="utf-8",
    )

    class FakeBoxes:
        xyxy = _FakeTensor(
            np.array(
                [
                    [-5.0, 10.0, 25.0, 40.0],
                    [50.0, 20.0, 120.0, 110.0],
                    [30.0, 30.0, 30.0, 50.0],  # zero-width degenerate box
                ],
                dtype=np.float32,
            )
        )
        conf = _FakeTensor(np.array([0.72, 0.91, 0.99], dtype=np.float32))
        cls = _FakeTensor(np.array([0, 64, 0], dtype=np.int64))

        def __len__(self) -> int:
            return 3

    class FakeYOLO:
        def __init__(self, weights_path: str):
            self.weights_path = weights_path
            self.names = {0: "No Entry", 64: "Stop"}
            self.calls = []

        def predict(self, frame, **kwargs):
            self.calls.append((frame.shape, kwargs))
            return [SimpleNamespace(boxes=FakeBoxes())]

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))

    detector = TrafficSignDetector(
        weights_path=tmp_path / "best.pt",
        labels_path=csv_path,
        device="cpu",
        imgsz=640,
        conf=0.25,
        iou=0.45,
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 2
    assert detections[0].class_id == 64
    assert detections[0].label == "Dừng lại"
    assert detections[0].box == (50, 20, 50, 80)
    assert round(detections[0].confidence, 2) == 0.91

    assert detections[1].class_id == 0
    assert detections[1].label == "Cấm đi ngược chiều"
    assert detections[1].box == (0, 10, 25, 30)
    assert round(detections[1].confidence, 2) == 0.72

    assert detector.model.calls[0][1]["imgsz"] == 640
    assert detector.model.calls[0][1]["agnostic_nms"] is True
