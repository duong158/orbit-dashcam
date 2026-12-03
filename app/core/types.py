"""Semantic labels and model results used by Orbit Dashcam."""

from __future__ import annotations

import time
from enum import IntEnum
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class SemanticClass(IntEnum):
    """Semantic segmentation classes for urban sidewalk scenes."""
    SIDEWALK = 0
    ROAD = 1
    OBSTACLE_GENERIC = 2
    PERSON = 3
    MOTORCYCLE = 4
    CAR = 5
    POLE = 6
    TREE = 7
    STAIRS = 8
    CONSTRUCTION = 9
    HOLE_DANGER = 10
    BACKGROUND = 11


class SegmentationResult(BaseModel):
    """Result from semantic segmentation model."""
    # Note: numpy arrays are not directly Pydantic-serializable,
    # so we store shape info and handle the array externally.
    class_mask_shape: tuple[int, int] = (480, 640)
    confidence: float = Field(default=1.0, ge=0, le=1)
    num_classes: int = 12
    timestamp: float = Field(default_factory=time.time)
    processing_time_ms: float = 0.0

    # Transient fields (not serialized)
    _class_mask: Optional[np.ndarray] = None
    _confidence_map: Optional[np.ndarray] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def set_masks(
        self,
        class_mask: np.ndarray,
        confidence_map: Optional[np.ndarray] = None,
    ):
        """Set the segmentation masks (not serialized in JSON)."""
        self._class_mask = class_mask
        self._confidence_map = confidence_map
        self.class_mask_shape = (class_mask.shape[0], class_mask.shape[1])

    def get_class_mask(self) -> Optional[np.ndarray]:
        return self._class_mask

    def get_confidence_map(self) -> Optional[np.ndarray]:
        return self._confidence_map
