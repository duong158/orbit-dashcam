"""Traffic boxes from a local YOLO or RT-DETRv2 checkpoint."""

from pathlib import Path

import cv2
import numpy as np

TRAFFIC_KINDS = {
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "bicycle": "two_wheeler",
    "motorcycle": "two_wheeler",
    "person": "person",
}


class TrafficDetector:
    def __init__(self, path: Path, device: str, imgsz: int = 480, conf: float = 0.35):
        import torch

        self.torch = torch
        self.imgsz = imgsz
        self.conf = conf

        if path.is_file():
            from ultralytics import YOLO

            self.backend = "yolo"
            self.model_name = path.stem
            self.yolo_device = "0" if device == "cuda" and torch.cuda.is_available() else "cpu"
            self.use_half = self.yolo_device != "cpu"
            self.model = YOLO(str(path))
            self.target_classes = [
                int(k) for k, v in self.model.names.items() if v in TRAFFIC_KINDS
            ]
            return

        from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

        self.backend = "rtdetr"
        self.model_name = "rtdetr-v2-s"
        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.processor = RTDetrImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = RTDetrV2ForObjectDetection.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
        ).to(self.device).eval()

    def detect(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        height, width = frame.shape[:2]
        if self.backend == "yolo":
            result = self.model.predict(
                frame,
                imgsz=self.imgsz,
                conf=self.conf,
                classes=self.target_classes,
                device=self.yolo_device,
                half=self.use_half,
                verbose=False,
            )[0]
            if result.boxes is None or len(result.boxes) == 0:
                return []
            objects = []
            xyxy = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            for coords, label in zip(xyxy, classes):
                kind = TRAFFIC_KINDS.get(self.model.names.get(int(label)))
                if kind is None:
                    continue
                x1, y1, x2, y2 = np.clip(
                    np.rint(coords).astype(int), 0, [width, height, width, height]
                ).tolist()
                if x2 > x1 and y2 > y1:
                    objects.append((kind, (x1, y1, x2 - x1, y2 - y1)))
            return objects

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with self.torch.inference_mode(), self.torch.autocast(
            "cuda", dtype=self.torch.float16, enabled=self.device.type == "cuda",
        ):
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, threshold=.5, target_sizes=[(height, width)],
        )[0]

        objects = []
        for coords, label in zip(result["boxes"].cpu().tolist(), result["labels"].cpu().tolist()):
            kind = TRAFFIC_KINDS.get(self.model.config.id2label[label])
            if kind is None:
                continue
            x1, y1, x2, y2 = np.clip(np.rint(coords).astype(int), 0, [width, height, width, height]).tolist()
            if x2 > x1 and y2 > y1:
                objects.append((kind, (x1, y1, x2 - x1, y2 - y1)))
        return objects
