"""Relative scene depth from a local Depth Anything V2 checkpoint."""

from pathlib import Path

import cv2
import numpy as np


class DepthAnythingV2Model:
    def __init__(self, path: Path, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.image_processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True)
        self.model.to(self.device).eval()

    def predict_inverse_depth(self, frame: np.ndarray) -> np.ndarray:
        """Return unitless inverse depth, where higher values are nearer."""
        import torch
        from PIL import Image

        h, w = frame.shape[:2]
        rgb_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scale = 280 / max(h, w)
        options = {
            "size": {"height": max(112, round(h * scale / 14) * 14),
                     "width": max(112, round(w * scale / 14) * 14)},
            "keep_aspect_ratio": False,
        }
        inputs = self.image_processor(images=rgb_image, return_tensors="pt", **options)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                predicted_depth = self.model(**inputs).predicted_depth
            depth = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False,
            )
        return depth[0, 0].cpu().numpy()
