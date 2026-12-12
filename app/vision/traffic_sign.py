"""Vietnamese traffic sign detection from a local YOLO checkpoint."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from pydantic import BaseModel


class TrafficSignDetection(BaseModel):
    """Single detected traffic sign in frame pixel coordinates."""

    class_id: int
    label: str
    confidence: float
    box: tuple[int, int, int, int]


def load_vietnamese_labels(
    csv_path: Path | None,
    fallback: dict[int, str] | None = None,
) -> dict[int, str]:
    """Load class ID to Vietnamese label mapping from CSV, falling back when absent."""
    if csv_path is not None and csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            return {
                int(row["ID"]): row["classes-vn"].strip()
                for row in csv.DictReader(handle)
            }
    return {int(k): str(v) for k, v in (fallback or {}).items()}


class TrafficSignDetector:
    """Stateless YOLO traffic sign detector for per-frame dashcam analysis."""

    def __init__(
        self,
        weights_path: Path,
        labels_path: Path | None = None,
        device: str = "cuda",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
    ):
        import torch
        from ultralytics import YOLO

        self.device = "0" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.use_half = self.device != "cpu"
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.model = YOLO(str(weights_path))
        self.names = load_vietnamese_labels(
            labels_path, getattr(self.model, "names", None)
        )

    def detect(self, frame: np.ndarray) -> list[TrafficSignDetection]:
        """Run stateless sign detection on one BGR frame."""
        height, width = frame.shape[:2]
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            agnostic_nms=True,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        detections: list[TrafficSignDetection] = []
        for coords, score, class_id in zip(xyxy, scores, classes):
            x1, y1, x2, y2 = np.clip(
                np.rint(coords).astype(int),
                0,
                [width, height, width, height],
            ).tolist()
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 0 or box_h <= 0:
                continue
            cls_int = int(class_id)
            detections.append(
                TrafficSignDetection(
                    class_id=cls_int,
                    label=self.names.get(cls_int, str(cls_int)),
                    confidence=float(score),
                    box=(x1, y1, box_w, box_h),
                )
            )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections
