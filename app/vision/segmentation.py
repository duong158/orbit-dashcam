"""SegFormer road segmentation and a synthetic model for local tests."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from app.core.config import get_config, SegmentationModelConfig
from app.core.logger import get_logger
from app.core.types import SemanticClass, SegmentationResult
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = get_logger(__name__)


def _gaussian_blur_2d_gpu(tensor: torch.Tensor, sigma: float = 0.8) -> torch.Tensor:
    import torch
    kernel_size = 5
    x = torch.arange(kernel_size, dtype=tensor.dtype, device=tensor.device) - (kernel_size - 1) / 2
    gaussian_1d = torch.exp(-x.pow(2) / (2 * sigma ** 2))
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    gaussian_2d = gaussian_1d.unsqueeze(1) * gaussian_1d.unsqueeze(0)
    kernel = gaussian_2d.view(1, 1, kernel_size, kernel_size)

    padded = torch.nn.functional.pad(
        tensor.unsqueeze(0).unsqueeze(0),
        (2, 2, 2, 2),
        mode='replicate',
    )
    blurred = torch.nn.functional.conv2d(padded, kernel)
    return blurred.squeeze(0).squeeze(0)


class SegmentationModel(ABC):
    """Abstract base class for semantic segmentation models."""

    def __init__(self, config: SegmentationModelConfig):
        self.config = config
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights and prepare for inference."""
        ...

    @abstractmethod
    def predict(self, frame: np.ndarray) -> SegmentationResult:
        """
        Run segmentation on a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3)

        Returns:
            SegmentationResult with class mask and confidence map
        """
        ...

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def capture_temporal_state(self) -> dict | None:
        """Capture stream-specific inference state when the model has any."""
        return None

    def restore_temporal_state(self, state: dict | None) -> None:
        """Restore stream-specific inference state before prediction."""
        reset = getattr(self, "reset_temporal_state", None)
        if state is None and callable(reset):
            reset()


class MockSegmentationModel(SegmentationModel):
    """
    Mock segmentation model for pipeline testing.

    Generates plausible segmentation masks:
    - Bottom 40% of frame → sidewalk
    - Top 30% → background
    - Middle zone → mix of road, obstacles, and sidewalk
    - Random scattered obstacles (poles, trees, people)
    """

    def load(self) -> None:
        logger.info("Loading mock segmentation model")
        self._loaded = True

    def predict(self, frame: np.ndarray) -> SegmentationResult:
        start_time = time.time()
        h, w = frame.shape[:2]

        # Create base class mask
        class_mask = np.full((h, w), SemanticClass.BACKGROUND, dtype=np.uint8)

        # Bottom 45% → sidewalk
        sidewalk_start = int(h * 0.55)
        class_mask[sidewalk_start:, :] = SemanticClass.SIDEWALK

        # Middle band → partial road on right side
        road_start = int(h * 0.40)
        road_right_start = int(w * 0.65)
        class_mask[road_start:sidewalk_start, road_right_start:] = SemanticClass.ROAD

        # Add some random obstacles
        rng = np.random.default_rng()
        num_obstacles = rng.integers(2, 6)

        for _ in range(num_obstacles):
            obs_class = rng.choice([
                SemanticClass.PERSON,
                SemanticClass.POLE,
                SemanticClass.TREE,
                SemanticClass.MOTORCYCLE,
            ])
            # Place obstacle in middle-to-lower portion of frame
            cx = rng.integers(int(w * 0.1), int(w * 0.9))
            cy = rng.integers(int(h * 0.3), int(h * 0.8))
            obs_w = rng.integers(15, 50)
            obs_h = rng.integers(30, 80)

            y1 = max(0, cy - obs_h // 2)
            y2 = min(h, cy + obs_h // 2)
            x1 = max(0, cx - obs_w // 2)
            x2 = min(w, cx + obs_w // 2)
            class_mask[y1:y2, x1:x2] = obs_class

        # Generate confidence map (high confidence everywhere for mock)
        confidence_map = np.full((h, w), 0.85, dtype=np.float32)
        # Lower confidence at boundaries
        confidence_map[:int(h * 0.05), :] = 0.5
        confidence_map[-int(h * 0.05):, :] = 0.7

        elapsed_ms = (time.time() - start_time) * 1000

        result = SegmentationResult(
            confidence=float(np.mean(confidence_map)),
            num_classes=self.config.num_classes,
            processing_time_ms=elapsed_ms,
        )
        result.set_masks(class_mask, confidence_map)

        logger.debug(
            "Mock segmentation complete",
            processing_time_ms=f"{elapsed_ms:.1f}",
            frame_size=f"{w}x{h}",
        )
        return result


# Real segmentation models

class SegFormerSegmentationModel(SegmentationModel):
    """
    SegFormer semantic segmentation using Hugging Face transformers.

    Supports both Cityscapes checkpoints and local checkpoints already trained
    on the application's compact semantic taxonomy.
    """

    def load(self) -> None:
        self.model_name = "SegFormer"
        logger.info(
            "Loading SegFormer segmentation model",
            weights_path=self.config.weights_path,
            device=self.config.device,
        )
        try:
            import torch
            import torch.nn.functional as F
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        except ImportError as e:
            logger.error("Failed to import torch or transformers. Make sure 'ml' dependencies are installed.")
            raise e

        # Cache imports as instance attributes to avoid per-frame import overhead
        self._torch = torch
        self._F = F

        self.device = torch.device("cuda" if torch.cuda.is_available() and self.config.device == "cuda" else "cpu")

        model_name = self.config.weights_path or "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
        model_path = Path(model_name)
        if not model_path.is_absolute():
            project_path = Path(__file__).resolve().parents[2] / model_path
            if project_path.exists():
                model_path = project_path

        local_model = model_path.exists()
        if model_name.startswith("models/") and not local_model:
            raise FileNotFoundError(
                f"Segmentation checkpoint not found: {model_name}"
            )
        revision = self.config.revision.strip() or None
        if not local_model and revision is None:
            raise ValueError(
                "Remote segmentation checkpoints require a pinned revision"
            )
        resolved_model = str(model_path) if local_model else model_name
        self.image_processor = SegformerImageProcessor.from_pretrained(
            resolved_model,
            local_files_only=local_model,
            revision=revision,
        )
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            resolved_model,
            local_files_only=local_model,
            revision=revision,
        )
        self.model.to(self.device)
        self._channels_last = self.device.type == "cuda"
        if self._channels_last:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            self.model.to(memory_format=torch.channels_last)
        self.model.eval()

        model_labels = {
            int(index): str(label).lower()
            for index, label in self.model.config.id2label.items()
        }
        internal_labels = {semantic.name.lower() for semantic in SemanticClass}
        if set(model_labels.values()).issubset(internal_labels):
            self.cityscapes_mapping = {
                index: SemanticClass[label.upper()]
                for index, label in model_labels.items()
            }
        else:
            # Map Cityscapes Train IDs (0-18) to our SemanticClass enums.
            self.cityscapes_mapping = {
                0: SemanticClass.ROAD,
                1: SemanticClass.SIDEWALK,
                2: SemanticClass.BACKGROUND,
                3: SemanticClass.OBSTACLE_GENERIC,
                4: SemanticClass.OBSTACLE_GENERIC,
                5: SemanticClass.POLE,
                6: SemanticClass.OBSTACLE_GENERIC,
                7: SemanticClass.OBSTACLE_GENERIC,
                8: SemanticClass.TREE,
                9: SemanticClass.BACKGROUND,
                10: SemanticClass.BACKGROUND,
                11: SemanticClass.PERSON,
                12: SemanticClass.PERSON,
                13: SemanticClass.CAR,
                14: SemanticClass.CAR,
                15: SemanticClass.CAR,
                16: SemanticClass.OBSTACLE_GENERIC,
                17: SemanticClass.MOTORCYCLE,
                18: SemanticClass.MOTORCYCLE,
            }

        self.road_model_id = next(
            index for index, label in model_labels.items() if label == "road"
        )
        self.sidewalk_model_id = next(
            index for index, label in model_labels.items() if label == "sidewalk"
        )

        self.reset_temporal_state()
        self._loaded = True
        logger.info("SegFormer segmentation model loaded successfully", device=str(self.device))

    def reset_temporal_state(self) -> None:
        """Discard history when starting a new camera or video sequence."""
        self._previous_gray: np.ndarray | None = None
        self._previous_ground_probabilities: np.ndarray | None = None
        self._ema_probabilities: np.ndarray | None = None
        self._previous_model_predictions: np.ndarray | None = None

    def capture_temporal_state(self) -> dict:
        """Capture temporal arrays so multiple streams cannot contaminate."""
        return {
            "previous_gray": self._previous_gray,
            "previous_ground_probabilities": (
                self._previous_ground_probabilities
            ),
            "ema_probabilities": self._ema_probabilities,
            "previous_model_predictions": self._previous_model_predictions,
        }

    def restore_temporal_state(self, state: dict | None) -> None:
        """Activate one stream's temporal arrays before running inference."""
        if state is None:
            self.reset_temporal_state()
            return
        self._previous_gray = state.get("previous_gray")
        self._previous_ground_probabilities = state.get(
            "previous_ground_probabilities"
        )
        self._ema_probabilities = state.get("ema_probabilities")
        self._previous_model_predictions = state.get(
            "previous_model_predictions"
        )

    def _infer_probabilities(
        self,
        frame: np.ndarray,
        input_size: list[int] | None = None,
    ) -> np.ndarray | torch.Tensor:
        """Run one SegFormer pass and return probabilities at frame resolution."""
        torch = self._torch
        F = self._F

        h, w = frame.shape[:2]
        requested_size = input_size or self.config.input_size
        input_h, input_w = (int(value) for value in requested_size)

        # Optimize preprocessing: use cv2.resize and convert BGR to RGB
        resized = cv2.resize(frame, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
        resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Convert to tensor and copy to target device first, then scale & normalize on GPU
        tensor = torch.from_numpy(resized_rgb).permute(2, 0, 1).to(self.device)
        tensor = tensor.float().div(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)
        tensor = (tensor - mean) / std

        pixel_values = tensor.unsqueeze(0)
        if self._channels_last:
            pixel_values = pixel_values.to(memory_format=torch.channels_last)
        inputs = {"pixel_values": pixel_values}

        use_fp16 = (
            self.config.use_fp16
            and self.device.type == "cuda"
        )
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=use_fp16,
        ):
            logits = self.model(**inputs).logits

            upscaled_logits = F.interpolate(
                logits,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            probabilities = F.softmax(upscaled_logits, dim=1).squeeze(0)

        if self.device.type == "cuda":
            return probabilities
        return probabilities.cpu().numpy().astype(np.float32)

    @staticmethod
    def _blend_ground_refinement(
        probabilities: np.ndarray,
        ground_probabilities: np.ndarray,
        crop_start: int,
        max_weight: float,
    ) -> np.ndarray:
        """Feather a high-resolution ground crop into full-frame probabilities."""
        refined = probabilities.copy()
        crop_h = ground_probabilities.shape[1]
        if crop_h == 0 or max_weight <= 0:
            return refined

        ramp_length = max(1, int(round(crop_h * 0.2)))
        ramp = np.clip(
            np.arange(crop_h, dtype=np.float32) / ramp_length,
            0.0,
            1.0,
        )
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        weights = (max_weight * ramp)[None, :, None]

        refined[:, crop_start:, :] = (
            refined[:, crop_start:, :] * (1.0 - weights)
            + ground_probabilities * weights
        )
        refined /= np.maximum(np.sum(refined, axis=0, keepdims=True), 1e-6)
        return refined

    @staticmethod
    def _apply_road_logit_bias(
        probabilities: np.ndarray | torch.Tensor,
        road_model_id: int,
        road_logit_bias: float,
        far_road_logit_bias: float,
        far_region: list[float],
    ) -> np.ndarray | torch.Tensor:
        """Calibrate road confidence globally and in the distant ground band."""
        if road_logit_bias == 0.0 and far_road_logit_bias == 0.0:
            return probabilities

        import sys
        if "torch" in sys.modules:
            import torch
            if isinstance(probabilities, torch.Tensor):
                height, width = probabilities.shape[1:]
                bias = torch.full(
                    (height, width),
                    road_logit_bias,
                    dtype=torch.float32,
                    device=probabilities.device,
                )
                far_start = int(height * far_region[0])
                far_end = max(int(height * far_region[1]), far_start + 1)
                bias[far_start:far_end] += far_road_logit_bias

                road_probability = probabilities[road_model_id]
                road_scale = torch.exp(bias)
                normalization = 1.0 + (road_scale - 1.0) * road_probability
                calibrated = probabilities / torch.maximum(
                    normalization.unsqueeze(0),
                    torch.tensor(1e-6, device=probabilities.device),
                )
                calibrated = calibrated.clone()
                calibrated[road_model_id] *= road_scale
                return calibrated

        height, width = probabilities.shape[1:]
        bias = np.full(
            (height, width),
            road_logit_bias,
            dtype=np.float32,
        )
        far_start = int(height * far_region[0])
        far_end = max(int(height * far_region[1]), far_start + 1)
        bias[far_start:far_end] += far_road_logit_bias

        road_probability = probabilities[road_model_id]
        road_scale = np.exp(bias)
        normalization = 1.0 + (road_scale - 1.0) * road_probability
        calibrated = probabilities / np.maximum(
            normalization[None, :, :],
            1e-6,
        )
        calibrated[road_model_id] *= road_scale
        return calibrated.astype(np.float32)

    @staticmethod
    def _blend_temporal_ground(
        current_ground: np.ndarray,
        previous_ground: np.ndarray,
        validity: np.ndarray,
        history_weight: float,
        ambiguity_margin: float,
    ) -> np.ndarray:
        """
        Stabilize road/sidewalk competition without changing ground support.

        Only ambiguous current predictions use history. Strong new evidence
        remains responsive, and the road+sidewalk probability mass stays equal
        to the current frame so stale ground does not leak onto obstacles.
        """
        current_mass = np.sum(current_ground, axis=0)
        previous_mass = np.sum(previous_ground, axis=0)
        current_ratio = current_ground[1] / np.maximum(current_mass, 1e-6)
        previous_ratio = previous_ground[1] / np.maximum(previous_mass, 1e-6)

        normalized_margin = (
            np.abs(current_ground[1] - current_ground[0])
            / np.maximum(current_mass, 1e-6)
        )
        ambiguity = np.clip(
            1.0 - normalized_margin / ambiguity_margin,
            0.0,
            1.0,
        )
        has_history = (previous_mass > 1e-4).astype(np.float32)
        blend_weight = (
            history_weight
            * ambiguity
            * np.clip(validity, 0.0, 1.0)
            * has_history
        )
        sidewalk_ratio = (
            current_ratio * (1.0 - blend_weight)
            + previous_ratio * blend_weight
        )
        # History may conservatively retain a previous road decision, but it
        # must never hide fresh evidence that the current surface is road.
        current_is_road = current_ratio < 0.5
        sidewalk_ratio[current_is_road] = np.minimum(
            sidewalk_ratio[current_is_road],
            current_ratio[current_is_road],
        )

        blended = np.empty_like(current_ground)
        blended[0] = current_mass * (1.0 - sidewalk_ratio)
        blended[1] = current_mass * sidewalk_ratio
        return blended

    def _stabilize_ground_probabilities(
        self,
        frame: np.ndarray,
        probabilities: np.ndarray | torch.Tensor,
    ) -> np.ndarray | torch.Tensor:
        """Motion-compensated temporal smoothing for road and sidewalk only."""
        import sys
        is_tensor = False
        if "torch" in sys.modules:
            import torch
            if isinstance(probabilities, torch.Tensor):
                is_tensor = True

        if not self.config.temporal_smoothing_enabled:
            self.reset_temporal_state()
            return probabilities

        if is_tensor:
            probabilities = probabilities.cpu().numpy().astype(np.float32)

        # Narrow the type of probabilities to np.ndarray for the static analyzer
        assert isinstance(probabilities, np.ndarray)

        frame_h, frame_w = frame.shape[:2]
        temporal_w = min(frame_w, self.config.temporal_max_width)
        temporal_h = max(1, int(round(frame_h * temporal_w / frame_w)))
        temporal_size = (temporal_w, temporal_h)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if (frame_w, frame_h) != temporal_size:
            gray = cv2.resize(gray, temporal_size, interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.float32) / 255.0

        current_ground = np.stack(
            [
                cv2.resize(
                    probabilities[self.road_model_id],
                    temporal_size,
                    interpolation=cv2.INTER_AREA,
                ),
                cv2.resize(
                    probabilities[self.sidewalk_model_id],
                    temporal_size,
                    interpolation=cv2.INTER_AREA,
                ),
            ]
        ).astype(np.float32)

        previous_gray = self._previous_gray
        previous_ground = self._previous_ground_probabilities
        if (
            previous_gray is None
            or previous_ground is None
            or previous_gray.shape != gray.shape
        ):
            self._previous_gray = gray
            self._previous_ground_probabilities = current_ground
            return probabilities

        flow = cv2.calcOpticalFlowFarneback(
            gray,
            previous_gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=15,
            iterations=2,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        grid_x, grid_y = np.meshgrid(
            np.arange(temporal_w, dtype=np.float32),
            np.arange(temporal_h, dtype=np.float32),
        )
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]
        warped_gray = cv2.remap(
            previous_gray,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        residual = np.abs(gray - warped_gray)
        if float(np.mean(residual)) >= self.config.temporal_scene_cut_threshold:
            self._previous_gray = gray
            self._previous_ground_probabilities = current_ground
            return probabilities

        warped_ground = np.stack(
            [
                cv2.remap(
                    previous_ground[channel],
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                for channel in range(2)
            ]
        )
        validity = np.clip(
            1.0 - residual / self.config.temporal_photometric_threshold,
            0.0,
            1.0,
        )
        stabilized_ground = self._blend_temporal_ground(
            current_ground,
            warped_ground,
            validity,
            self.config.temporal_history_weight,
            self.config.temporal_ambiguity_margin,
        )

        self._previous_gray = gray
        self._previous_ground_probabilities = stabilized_ground

        current_mass = (
            probabilities[self.road_model_id]
            + probabilities[self.sidewalk_model_id]
        )
        sidewalk_ratio = stabilized_ground[1] / np.maximum(
            np.sum(stabilized_ground, axis=0),
            1e-6,
        )
        if temporal_size != (frame_w, frame_h):
            sidewalk_ratio = cv2.resize(
                sidewalk_ratio,
                (frame_w, frame_h),
                interpolation=cv2.INTER_LINEAR,
            )

        stabilized = probabilities.copy()
        stabilized[self.road_model_id] = current_mass * (1.0 - sidewalk_ratio)
        stabilized[self.sidewalk_model_id] = current_mass * sidewalk_ratio
        return stabilized

    @staticmethod
    def _decode_cityscapes_probabilities(
        probabilities: np.ndarray | torch.Tensor,
        cityscapes_mapping: dict[int, SemanticClass],
        confidence_threshold: float,
        ground_family_threshold: float,
        road_model_id: int = 0,
        sidewalk_model_id: int = 1,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        """
        Decode model probabilities while preserving ambiguous ground pixels.

        Road and sidewalk often split probability mass near curbs. Treating
        each class independently would erase that region as background.
        """
        import sys
        if "torch" in sys.modules:
            import torch
            if isinstance(probabilities, torch.Tensor):
                _, h, w = probabilities.shape
                predictions = torch.argmax(probabilities, dim=0)
                confidence_map = torch.max(probabilities, dim=0).values.to(torch.float32)

                max_model_id = max(cityscapes_mapping, default=0)
                class_lookup = torch.full(
                    (max_model_id + 1,),
                    int(SemanticClass.BACKGROUND),
                    dtype=torch.uint8,
                    device=probabilities.device,
                )
                for city_id, our_class in cityscapes_mapping.items():
                    class_lookup[city_id] = int(our_class)
                class_mask = class_lookup[predictions.long()]

                road_prob = _gaussian_blur_2d_gpu(probabilities[road_model_id], 0.8)
                sidewalk_prob = _gaussian_blur_2d_gpu(probabilities[sidewalk_model_id], 0.8)
                ground_mass = probabilities[road_model_id] + probabilities[sidewalk_model_id]

                reliable_ground = ground_mass >= ground_family_threshold
                sidewalk_wins = sidewalk_prob > road_prob

                class_mask = torch.where(
                    reliable_ground & ~sidewalk_wins,
                    torch.tensor(int(SemanticClass.ROAD), dtype=torch.uint8, device=probabilities.device),
                    class_mask
                )
                class_mask = torch.where(
                    reliable_ground & sidewalk_wins,
                    torch.tensor(int(SemanticClass.SIDEWALK), dtype=torch.uint8, device=probabilities.device),
                    class_mask
                )

                low_confidence = confidence_map < confidence_threshold
                class_mask = torch.where(
                    low_confidence & ~reliable_ground,
                    torch.tensor(int(SemanticClass.BACKGROUND), dtype=torch.uint8, device=probabilities.device),
                    class_mask
                )
                return class_mask, confidence_map

        _, h, w = probabilities.shape
        predictions = np.argmax(probabilities, axis=0)
        confidence_map = np.max(probabilities, axis=0).astype(np.float32)
        max_model_id = max(cityscapes_mapping, default=0)
        class_lookup = np.full(
            max_model_id + 1,
            int(SemanticClass.BACKGROUND),
            dtype=np.uint8,
        )
        for city_id, our_class in cityscapes_mapping.items():
            class_lookup[city_id] = int(our_class)
        class_mask = class_lookup[predictions]

        road_prob = cv2.GaussianBlur(
            probabilities[road_model_id],
            (0, 0),
            sigmaX=0.8,
        )
        sidewalk_prob = cv2.GaussianBlur(
            probabilities[sidewalk_model_id],
            (0, 0),
            sigmaX=0.8,
        )
        ground_mass = (
            probabilities[road_model_id] + probabilities[sidewalk_model_id]
        )
        reliable_ground = ground_mass >= ground_family_threshold
        sidewalk_wins = sidewalk_prob > road_prob

        class_mask[reliable_ground & ~sidewalk_wins] = SemanticClass.ROAD
        class_mask[reliable_ground & sidewalk_wins] = SemanticClass.SIDEWALK

        low_confidence = confidence_map < confidence_threshold
        class_mask[low_confidence & ~reliable_ground] = SemanticClass.BACKGROUND
        return class_mask, confidence_map

    @staticmethod
    def _apply_morphology_cleanup(
        class_mask: np.ndarray,
        target_class_ids: list[int],
        kernel_size: int,
    ) -> np.ndarray:
        """Morphological opening+closing to remove island noise and fill holes.

        For each target class, opening removes small spurious regions that
        flicker in and out between frames, while closing fills small holes
        inside otherwise solid regions.  Both operations together produce
        smoother, more temporally-stable class boundaries.

        Args:
            class_mask: (H, W) uint8 array of SemanticClass enum values.
            target_class_ids: Class IDs to clean up (e.g. sidewalk, road).
            kernel_size: Diameter of the elliptical structuring element.

        Returns:
            Cleaned class_mask (modified in-place and returned).
        """
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        for class_id in target_class_ids:
            binary = (class_mask == class_id).astype(np.uint8)
            # Opening: erode then dilate — removes small island noise
            opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            # Closing: dilate then erode — fills small holes
            cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

            # Pixels that were this class but got removed by opening
            removed = (binary == 1) & (cleaned == 0)
            # Pixels that were NOT this class but got added by closing
            added = (binary == 0) & (cleaned == 1)

            class_mask[removed] = int(SemanticClass.BACKGROUND)
            class_mask[added] = class_id

        return class_mask

    def predict(self, frame: np.ndarray) -> SegmentationResult:
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        start_time = time.time()
        h, w = frame.shape[:2]

        probabilities = self._infer_probabilities(frame)

        if self.config.ground_refinement_enabled:
            import torch
            if isinstance(probabilities, torch.Tensor):
                probabilities = probabilities.cpu().numpy().astype(np.float32)
            crop_start = int(round(h * self.config.ground_crop_start))
            ground_crop = frame[crop_start:, :]
            if ground_crop.shape[0] >= 32:
                ground_probabilities = self._infer_probabilities(
                    ground_crop,
                    self.config.ground_refinement_input_size,
                )
                if isinstance(ground_probabilities, torch.Tensor):
                    ground_probabilities = ground_probabilities.cpu().numpy().astype(np.float32)
                probabilities = self._blend_ground_refinement(
                    probabilities,
                    ground_probabilities,
                    crop_start,
                    self.config.ground_refinement_weight,
                )

        probabilities = self._apply_road_logit_bias(
            probabilities,
            self.road_model_id,
            self.config.road_logit_bias,
            self.config.far_road_logit_bias,
            self.config.far_ground_region,
        )
        probabilities = self._stabilize_ground_probabilities(
            frame,
            probabilities,
        )

        import sys
        is_pytorch = False
        if "torch" in sys.modules:
            import torch
            if isinstance(probabilities, torch.Tensor):
                is_pytorch = True

        if is_pytorch:
            prev_preds = getattr(self, "_previous_model_predictions", None)
            if (
                self.config.probability_hysteresis_margin > 0.0
                and prev_preds is not None
                and prev_preds.shape == probabilities.shape[1:]
            ):
                margin = self.config.probability_hysteresis_margin
                h_idx, w_idx = torch.meshgrid(
                    torch.arange(probabilities.shape[1], device=probabilities.device),
                    torch.arange(probabilities.shape[2], device=probabilities.device),
                    indexing='ij'
                )
                probabilities = probabilities.clone()
                probabilities[prev_preds.long(), h_idx, w_idx] += margin

                prob_sum = torch.sum(probabilities, dim=0, keepdim=True)
                probabilities = probabilities / torch.maximum(prob_sum, torch.tensor(1e-6, device=probabilities.device))

            prev_ema = getattr(self, "_ema_probabilities", None)
            if (
                self.config.probability_ema_enabled
                and prev_ema is not None
                and prev_ema.shape == probabilities.shape
            ):
                alpha = self.config.probability_ema_alpha
                probabilities = alpha * probabilities + (1.0 - alpha) * prev_ema
                prob_sum = torch.sum(probabilities, dim=0, keepdim=True)
                probabilities = probabilities / torch.maximum(prob_sum, torch.tensor(1e-6, device=probabilities.device))
            self._ema_probabilities = probabilities
            self._previous_model_predictions = torch.argmax(probabilities, dim=0)
        else:
            prev_preds = getattr(self, "_previous_model_predictions", None)
            if (
                self.config.probability_hysteresis_margin > 0.0
                and prev_preds is not None
                and prev_preds.shape == probabilities.shape[1:]
            ):
                margin = self.config.probability_hysteresis_margin
                h_idx, w_idx = np.indices(probabilities.shape[1:])
                probabilities[prev_preds, h_idx, w_idx] += margin

                # Re-normalise
                prob_sum = np.sum(probabilities, axis=0, keepdims=True)
                probabilities = probabilities / np.maximum(prob_sum, 1e-6)

            prev_ema = getattr(self, "_ema_probabilities", None)
            if (
                self.config.probability_ema_enabled
                and prev_ema is not None
                and prev_ema.shape == probabilities.shape
            ):
                alpha = self.config.probability_ema_alpha
                probabilities = alpha * probabilities + (1.0 - alpha) * prev_ema
                # Re-normalise so class probabilities still sum to 1.
                prob_sum = np.sum(probabilities, axis=0, keepdims=True)
                probabilities = probabilities / np.maximum(prob_sum, 1e-6)
            self._ema_probabilities = probabilities
            self._previous_model_predictions = np.argmax(probabilities, axis=0)

        class_mask, confidence_map = self._decode_cityscapes_probabilities(
            probabilities,
            self.cityscapes_mapping,
            self.config.confidence_threshold,
            self.config.ground_family_threshold,
            self.road_model_id,
            self.sidewalk_model_id,
        )
        if is_pytorch:
            class_mask = class_mask.cpu().numpy().astype(np.uint8)
            confidence_map = confidence_map.cpu().numpy().astype(np.float32)

        # ── Spatial Median Filter ──────────────────────────────────────
        # Removes isolated 1px/2px spatial noise which presents as temporal flickering
        if self.config.mask_median_blur_kernel > 0:
            kernel = self.config.mask_median_blur_kernel
            if kernel % 2 == 0:
                kernel += 1
            # class_mask is a uint8 array of SemanticClass enum values
            class_mask = cv2.medianBlur(class_mask.astype(np.uint8), kernel)

        # ── Morphological Cleanup ──────────────────────────────────────
        # Opening removes small island noise; closing fills small holes.
        # Applied per-class to avoid merging distinct semantic regions.
        if self.config.morphology_enabled and self.config.morphology_classes:
            target_ids = [
                int(sc)
                for sc in SemanticClass
                if sc.name.lower() in self.config.morphology_classes
            ]
            if target_ids:
                class_mask = self._apply_morphology_cleanup(
                    class_mask.astype(np.uint8),
                    target_ids,
                    self.config.morphology_kernel_size,
                )

        elapsed_ms = (time.time() - start_time) * 1000

        result = SegmentationResult(
            confidence=float(np.mean(confidence_map)),
            num_classes=len(self.cityscapes_mapping),
            processing_time_ms=elapsed_ms,
        )
        result.set_masks(
            class_mask,
            confidence_map,
        )

        logger.debug(
            f"{getattr(self, 'model_name', 'Segmentation')} segmentation complete",
            processing_time_ms=f"{elapsed_ms:.1f}",
            frame_size=f"{w}x{h}",
            mean_confidence=f"{float(np.mean(confidence_map)):.3f}",
        )
        return result


def create_segmentation_model(config: SegmentationModelConfig | None = None) -> SegmentationModel:
    config = config or get_config().models.segmentation
    if config.type == "mock":
        return MockSegmentationModel(config)
    if config.type == "segformer":
        return SegFormerSegmentationModel(config)
    raise ValueError(f"Unsupported segmentation model: {config.type}")
