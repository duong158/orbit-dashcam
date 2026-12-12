"""Configuration for the Orbit Dashcam server and models."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False


class ApiConfig(BaseModel):
    max_image_bytes: int = Field(
        default=8 * 1024 * 1024,
        ge=64 * 1024,
        le=64 * 1024 * 1024,
    )
    max_image_pixels: int = Field(
        default=12_000_000,
        ge=65_536,
        le=64_000_000,
    )
    max_pending_analyses: int = Field(default=1, ge=1, le=32)
    max_navigation_sessions: int = Field(default=8, ge=1, le=128)
    navigation_session_ttl_seconds: int = Field(
        default=300,
        ge=30,
        le=86_400,
    )


class FrameProcessingConfig(BaseModel):
    web_analysis_max_width: int = Field(default=320, ge=256, le=1920)
    web_jpeg_quality: float = Field(default=0.72, ge=0.4, le=0.95)


class LoggingConfig(BaseModel):
    level: str = "DEBUG"
    format: str = "console"


class SegmentationModelConfig(BaseModel):
    type: str = "mock"
    weights_path: str = ""
    revision: str = ""
    device: str = "cpu"
    input_size: list[int] = Field(default_factory=lambda: [512, 512])
    confidence_threshold: float = 0.5
    num_classes: int = 12
    use_fp16: bool = False
    ground_refinement_enabled: bool = True
    ground_refinement_input_size: list[int] = Field(
        default_factory=lambda: [384, 384]
    )
    ground_crop_start: float = Field(default=0.25, ge=0.0, le=0.75)
    ground_refinement_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    ground_family_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    road_logit_bias: float = Field(default=0.0, ge=-2.0, le=2.0)
    far_road_logit_bias: float = Field(default=0.0, ge=-2.0, le=2.0)
    far_ground_region: list[float] = Field(
        default_factory=lambda: [0.25, 0.65]
    )
    temporal_smoothing_enabled: bool = True
    probability_ema_enabled: bool = Field(
        default=False,
        description="Apply EMA smoothing across all probability channels "
        "before argmax.  Reduces flickering for every class, not "
        "just road/sidewalk.",
    )
    probability_ema_alpha: float = Field(
        default=0.4,
        ge=0.05,
        le=1.0,
        description="Weight of the *current* frame in the EMA blend. "
        "Lower values give smoother but more sluggish predictions.",
    )
    probability_hysteresis_margin: float = Field(
        default=0.04,
        ge=0.0,
        le=0.5,
        description="Bonus probability added to the *previously predicted class* "
        "to resist rapid toggling. Prevents flickering when two classes "
        "are very close in probability.",
    )
    mask_median_blur_kernel: int = Field(
        default=5,
        ge=0,
        le=15,
        description="Kernel size for spatial median filtering on the final class mask "
        "(0 to disable). Removes isolated 1px/2px flickering speckles.",
    )
    morphology_enabled: bool = Field(
        default=True,
        description="Apply morphological opening+closing after median blur "
        "to remove island noise and fill small holes in the mask, "
        "reducing flickering at class boundaries.",
    )
    morphology_kernel_size: int = Field(
        default=5,
        ge=3,
        le=15,
        description="Elliptical kernel size for morphological operations. "
        "Larger values remove bigger noise but lose fine boundary detail.",
    )
    morphology_classes: list[str] = Field(
        default_factory=lambda: ["sidewalk", "road"],
        description="Semantic class names to apply morphology cleanup to. "
        "Only the most flickering-prone classes should be listed.",
    )
    temporal_history_weight: float = Field(default=0.95, ge=0.0, le=0.99)
    temporal_ambiguity_margin: float = Field(default=0.90, gt=0.0, le=1.0)
    temporal_max_width: int = Field(default=96, ge=64, le=1280)
    temporal_photometric_threshold: float = Field(
        default=0.12,
        gt=0.0,
        le=1.0,
    )
    temporal_scene_cut_threshold: float = Field(
        default=0.22,
        gt=0.0,
        le=1.0,
    )


class DepthModelConfig(BaseModel):
    enabled: bool = True
    weights_path: str = "models/depth-anything-v2-small"
    device: str = "cuda"


class TrafficModelConfig(BaseModel):
    enabled: bool = True
    weights_path: str = "models/yolo11n-coco/yolo11n.pt"
    device: str = "cuda"
    imgsz: int = Field(default=480, ge=256, le=1280)
    conf_threshold: float = Field(default=0.35, ge=0.05, le=0.95)


class TrafficSignModelConfig(BaseModel):
    enabled: bool = True
    weights_path: str = "models/yolo-vn-traffic-sign/best.pt"
    labels_path: str = "models/yolo-vn-traffic-sign/classid.csv"
    device: str = "cuda"
    imgsz: int = Field(default=640, ge=256, le=1280)
    conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)


class ModelsConfig(BaseModel):
    segmentation: SegmentationModelConfig = Field(default_factory=SegmentationModelConfig)
    depth: DepthModelConfig = Field(default_factory=DepthModelConfig)
    traffic: TrafficModelConfig = Field(default_factory=TrafficModelConfig)
    traffic_sign: TrafficSignModelConfig = Field(default_factory=TrafficSignModelConfig)


class AppConfig(BaseModel):
    """Top-level application configuration."""
    server: ServerConfig = Field(default_factory=ServerConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    frame_processing: FrameProcessingConfig = Field(default_factory=FrameProcessingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)




def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file, return empty dict if not found."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}

_config: AppConfig | None = None


def load_config() -> AppConfig:
    global _config
    config_dir = Path(__file__).resolve().parents[1] / "settings"
    settings = _load_yaml(config_dir / "app.yaml")
    settings["models"] = _load_yaml(config_dir / "models.yaml")
    config = AppConfig.model_validate(settings)
    values = config.model_dump()
    for group, key, env in (
        ("server", "host", "SERVER_HOST"),
        ("server", "port", "SERVER_PORT"),
        ("logging", "level", "LOG_LEVEL"),
        ("api", "max_image_bytes", "MAX_IMAGE_BYTES"),
        ("api", "max_image_pixels", "MAX_IMAGE_PIXELS"),
        ("api", "max_pending_analyses", "MAX_PENDING_ANALYSES"),
        ("api", "max_navigation_sessions", "MAX_NAVIGATION_SESSIONS"),
        ("api", "navigation_session_ttl_seconds", "NAVIGATION_SESSION_TTL_SECONDS"),
    ):
        if env in os.environ:
            values[group][key] = os.environ[env]
    _config = AppConfig.model_validate(values)
    return _config


def get_config() -> AppConfig:
    return _config or load_config()
