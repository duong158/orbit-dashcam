import cv2
import numpy as np

from app.vision.lane_detection import (
    ROW_ANCHORS, _clrnet_markings, _has_interior_marking, _marking_contrast, _supports_boundaries,
    decode_clrnet_ego_lane, decode_ego_lane,
)


def _logits(left, right):
    logits = np.full((1, 201, len(ROW_ANCHORS), 4), -10, dtype=np.float32)
    logits[0, 200, :, :] = 1
    logits[0, left, :, 1] = 5
    logits[0, right, :, 2] = 5
    return logits


def test_estimates_camera_position_between_continuous_boundaries():
    assert decode_ego_lane(_logits(50, 150)).position == "center"
    assert decode_ego_lane(_logits(80, 160)).position == "left"
    assert decode_ego_lane(_logits(20, 120)).position == "right"


def test_clrnet_selects_ego_boundaries_and_holds_on_a_missing_boundary():
    logits = np.zeros((1, 192, 78), dtype=np.float32)
    logits[0, :, 0] = 8
    for index, (x, score) in enumerate(((.10, 9), (.30, 8), (.69, 8), (.73, 6))):
        logits[0, index, :2] = (0, score)
        logits[0, index, 5] = .8
        logits[0, index, 6:] = x

    lane = decode_clrnet_ego_lane(logits, .45)
    assert lane.position == "center"
    assert np.isclose(lane.left[0][0], .30)
    assert np.isclose(lane.right[0][0], .69)
    assert lane.left[0][1] < lane.left[-1][1]

    logits[0, 2:4, :2] = (8, 0)
    missing = decode_clrnet_ego_lane(logits, .45)
    assert missing.position == "unknown" and missing.hold_allowed


def test_clrnet_markings_survive_without_an_ego_lane_pair():
    logits = np.zeros((1, 192, 78), dtype=np.float32)
    logits[0, :, 0] = 8
    for index, (x, margin) in enumerate(((.30, 2), (.32, 1), (.10, -.3), (.70, -.5))):
        logits[0, index, :2] = (0, margin)
        logits[0, index, 5] = .8
        logits[0, index, 6:] = x

    assert decode_clrnet_ego_lane(logits, .45).position == "unknown"
    markings = _clrnet_markings(logits, .45)
    np.testing.assert_allclose([line[0][0] for line in markings], [.30, .10])
    assert all(line[0][1] < line[-1][1] for line in markings)


def test_rejects_single_boundary_and_skips_a_single_bad_anchor():
    missing = decode_ego_lane(_logits(50, 200))
    assert missing.position == "unknown" and missing.hold_allowed
    logits = _logits(50, 150)
    logits[0, 195, 10, 2] = 9
    lane = decode_ego_lane(logits)
    assert lane.position == "center"
    assert len(lane.left) == len(ROW_ANCHORS) - 1
    assert max(x for x, _ in lane.right) < .8


def test_selects_near_continuous_section_without_joining_competing_tracks():
    logits = _logits(50, 150)
    logits[0, 150, :8, 2] = -10
    logits[0, 112, :8, 2] = 5
    lane = decode_ego_lane(logits)
    assert lane.position == "center"
    assert lane.right[0][1] >= float(ROW_ANCHORS[8])
    assert all(x > .7 for x, _ in lane.right)


def test_interior_marking_rejects_two_lanes_mistaken_for_one():
    lane = decode_ego_lane(_logits(50, 150))
    road = np.full((270, 480, 3), 48, dtype=np.uint8)
    cv2.line(road, (120, 190), (120, 269), (215, 215, 215), 3)
    cv2.line(road, (360, 190), (360, 269), (215, 215, 215), 3)
    assert _supports_boundaries(_marking_contrast(road), lane)
    assert not _has_interior_marking(_marking_contrast(road), lane)
    cv2.line(road, (240, 206), (242, 255), (215, 215, 215), 3)
    assert _has_interior_marking(_marking_contrast(road), lane)
