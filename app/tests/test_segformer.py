"""
Tests for the SegFormer semantic segmentation model.
"""

from __future__ import annotations


import numpy as np
import pytest

from app.core.config import SegmentationModelConfig
from app.core.types import SemanticClass
from app.vision.segmentation import (
    SegFormerSegmentationModel,
    create_segmentation_model,
)


def test_segformer_factory():
    """Verify that the factory creates the SegFormer model when configured."""
    config = SegmentationModelConfig(
        type="segformer",
        weights_path="nvidia/segformer-b2-finetuned-cityscapes-1024-1024",
        device="cpu",
        input_size=[1024, 1024],
        confidence_threshold=0.5,
        num_classes=19
    )
    model = create_segmentation_model(config)
    assert isinstance(model, SegFormerSegmentationModel)
    assert model.config.type == "segformer"


def test_unknown_segmentation_model_type_is_rejected():
    config = SegmentationModelConfig(type="unknown-backend")

    with pytest.raises(
        ValueError,
        match="Unsupported segmentation model",
    ):
        create_segmentation_model(config)


def test_ground_refinement_blends_only_below_crop_boundary():
    full = np.zeros((3, 6, 4), dtype=np.float32)
    full[0] = 1.0
    crop = np.zeros((3, 4, 4), dtype=np.float32)
    crop[1] = 1.0

    refined = SegFormerSegmentationModel._blend_ground_refinement(
        full,
        crop,
        crop_start=2,
        max_weight=0.8,
    )

    assert np.allclose(refined[:, :2], full[:, :2])
    assert np.all(refined[1, -1] > refined[0, -1])
    assert np.allclose(np.sum(refined, axis=0), 1.0)


def test_road_logit_bias_preserves_probability_mass_and_reduces_road():
    probabilities = np.full((3, 4, 2), 0.1, dtype=np.float32)
    probabilities[0] = 0.6
    probabilities[1] = 0.3

    calibrated = SegFormerSegmentationModel._apply_road_logit_bias(
        probabilities,
        road_model_id=0,
        road_logit_bias=-0.5,
        far_road_logit_bias=-0.3,
        far_region=[0.25, 0.75],
    )

    assert np.allclose(calibrated.sum(axis=0), 1.0)
    assert np.all(calibrated[0] < probabilities[0])
    assert np.all(calibrated[0, 1:3] < calibrated[0, [0, 3]])


def test_neutral_ground_calibration_preserves_road_winner():
    probabilities = np.zeros((19, 4, 4), dtype=np.float32)
    probabilities[0] = 0.52
    probabilities[1] = 0.43
    probabilities[2] = 0.05
    mapping = {
        0: SemanticClass.ROAD,
        1: SemanticClass.SIDEWALK,
        2: SemanticClass.BACKGROUND,
    }

    calibrated = SegFormerSegmentationModel._apply_road_logit_bias(
        probabilities,
        road_model_id=0,
        road_logit_bias=0.0,
        far_road_logit_bias=0.0,
        far_region=[0.25, 0.65],
    )
    class_mask, _ = (
        SegFormerSegmentationModel._decode_cityscapes_probabilities(
            calibrated,
            mapping,
            confidence_threshold=0.5,
            ground_family_threshold=0.55,
        )
    )

    assert calibrated is probabilities
    assert np.all(class_mask == SemanticClass.ROAD)


def test_combined_ground_confidence_preserves_sidewalk_label():
    probabilities = np.zeros((19, 3, 3), dtype=np.float32)
    probabilities[0] = 0.34
    probabilities[1] = 0.41
    probabilities[2] = 0.25
    mapping = {
        0: SemanticClass.ROAD,
        1: SemanticClass.SIDEWALK,
        2: SemanticClass.BACKGROUND,
    }

    class_mask, confidence = (
        SegFormerSegmentationModel._decode_cityscapes_probabilities(
            probabilities,
            mapping,
            confidence_threshold=0.5,
            ground_family_threshold=0.55,
        )
    )

    assert np.all(class_mask == SemanticClass.SIDEWALK)
    assert np.allclose(confidence, 0.41)


def test_low_confidence_non_ground_pixels_still_become_background():
    probabilities = np.zeros((19, 2, 2), dtype=np.float32)
    probabilities[2] = 0.4
    probabilities[3] = 0.35
    probabilities[0] = 0.15
    probabilities[1] = 0.1
    mapping = {
        0: SemanticClass.ROAD,
        1: SemanticClass.SIDEWALK,
        2: SemanticClass.BACKGROUND,
        3: SemanticClass.OBSTACLE_GENERIC,
    }

    class_mask, _ = SegFormerSegmentationModel._decode_cityscapes_probabilities(
        probabilities,
        mapping,
        confidence_threshold=0.5,
        ground_family_threshold=0.55,
    )

    assert np.all(class_mask == SemanticClass.BACKGROUND)


def test_temporal_ground_blend_does_not_hide_new_road_evidence():
    current = np.zeros((2, 3, 3), dtype=np.float32)
    current[0] = 0.52
    current[1] = 0.48
    previous = np.zeros_like(current)
    previous[0] = 0.25
    previous[1] = 0.75

    blended = SegFormerSegmentationModel._blend_temporal_ground(
        current,
        previous,
        validity=np.ones((3, 3), dtype=np.float32),
        history_weight=0.7,
        ambiguity_margin=0.35,
    )

    assert np.all(blended[0] > blended[1])
    assert np.allclose(blended, current)
    assert np.allclose(np.sum(blended, axis=0), np.sum(current, axis=0))


def test_temporal_ground_blend_keeps_strong_current_evidence():
    current = np.zeros((2, 2, 2), dtype=np.float32)
    current[0] = 0.8
    current[1] = 0.2
    previous = np.zeros_like(current)
    previous[0] = 0.1
    previous[1] = 0.9

    blended = SegFormerSegmentationModel._blend_temporal_ground(
        current,
        previous,
        validity=np.ones((2, 2), dtype=np.float32),
        history_weight=0.7,
        ambiguity_margin=0.35,
    )

    assert np.allclose(blended, current)


def test_temporal_stabilizer_resets_when_frame_shape_changes():
    config = SegmentationModelConfig(
        temporal_smoothing_enabled=True,
        temporal_max_width=64,
    )
    model = SegFormerSegmentationModel(config)
    model.road_model_id = 0
    model.sidewalk_model_id = 1
    model.reset_temporal_state()

    first = np.zeros((3, 40, 60), dtype=np.float32)
    first[0] = 0.45
    first[1] = 0.55
    first[2] = 0.0
    model._stabilize_ground_probabilities(
        np.zeros((40, 60, 3), dtype=np.uint8),
        first,
    )

    second = np.zeros((3, 30, 50), dtype=np.float32)
    second[0] = 0.55
    second[1] = 0.45
    stabilized = model._stabilize_ground_probabilities(
        np.zeros((30, 50, 3), dtype=np.uint8),
        second,
    )

    assert np.allclose(stabilized, second)
    assert model._previous_gray.shape == (30, 50)


def test_temporal_stabilizer_resets_on_scene_cut():
    config = SegmentationModelConfig(
        temporal_smoothing_enabled=True,
        temporal_max_width=64,
        temporal_scene_cut_threshold=0.2,
    )
    model = SegFormerSegmentationModel(config)
    model.road_model_id = 0
    model.sidewalk_model_id = 1
    model.reset_temporal_state()

    previous = np.zeros((3, 32, 48), dtype=np.float32)
    previous[0] = 0.2
    previous[1] = 0.8
    model._stabilize_ground_probabilities(
        np.zeros((32, 48, 3), dtype=np.uint8),
        previous,
    )

    current = np.zeros((3, 32, 48), dtype=np.float32)
    current[0] = 0.55
    current[1] = 0.45
    stabilized = model._stabilize_ground_probabilities(
        np.full((32, 48, 3), 255, dtype=np.uint8),
        current,
    )

    assert np.allclose(stabilized, current)
