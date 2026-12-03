import numpy as np

from app.vision.dashcam_depth import build_scene_depth


def test_objects_with_same_image_height_can_have_different_relative_depth():
    depth = np.tile(np.linspace(0, 1, 100, dtype=np.float32)[:, None], (1, 140))
    road = np.ones_like(depth, dtype=bool)
    boxes = [(18, 32, 24, 40), (77, 32, 24, 40), (0, 0, 1, 1)]
    for box, value in zip(boxes, (.72, .23)):
        x, y, w, h = box
        depth[y:y+h, x:x+w] = value
        road[y:y+h, x:x+w] = False
    depth[47, 29] = 5.0  # An outlier inside the close box.

    scene = build_scene_depth(depth, road, boxes)
    assert scene is not None
    assert scene.objects[0] > scene.objects[1]
    assert scene.objects[2] is None
    assert scene.rows[0] == 0 and scene.rows[-1] == 1
    assert all(a <= b for a, b in zip(scene.rows, scene.rows[1:]))


def test_no_scene_scale_without_valid_road_depth():
    depth = np.full((100, 140), .5, dtype=np.float32)
    assert build_scene_depth(depth, np.ones_like(depth, dtype=bool), []) is None
    assert build_scene_depth(depth, np.zeros_like(depth, dtype=bool), []) is None
