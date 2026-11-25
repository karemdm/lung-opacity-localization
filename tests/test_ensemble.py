import numpy as np

from lung_utils.ensemble import fuse_two_detectors


def _stub_fuse(boxes_list, scores_list, labels_list):
    """Return the first detector's normalised boxes so scaling can be checked."""
    return boxes_list[0], scores_list[0], labels_list[0]


def test_both_empty():
    assert fuse_two_detectors(([], [], []), ([], [], []), 640, _stub_fuse) == ([], [], [])


def test_one_empty_returns_other_in_pixels():
    det = ([[10, 20, 300, 400]], [0.9], [0])
    boxes, scores, labels = fuse_two_detectors(([], [], []), det, 640, _stub_fuse)
    assert boxes == [[10, 20, 300, 400]] and scores == [0.9] and labels == [0]
    boxes, _, _ = fuse_two_detectors(det, ([], [], []), 640, _stub_fuse)
    assert boxes == [[10, 20, 300, 400]]


def test_fusion_receives_normalised_and_returns_pixels():
    seen = {}

    def spy(boxes_list, scores_list, labels_list):
        seen["boxes"] = boxes_list
        return boxes_list[0], scores_list[0], labels_list[0]

    d1 = ([[64, 128, 320, 640]], [0.9], [0])
    d2 = ([[0, 0, 32, 32]], [0.5], [0])
    boxes, _, _ = fuse_two_detectors(d1, d2, 640, spy)
    assert np.allclose(seen["boxes"][0], [[0.1, 0.2, 0.5, 1.0]])
    assert np.allclose(boxes, [[64, 128, 320, 640]])


def test_boxes_outside_image_are_clipped_before_fusion():
    seen = {}

    def spy(boxes_list, scores_list, labels_list):
        seen["boxes"] = boxes_list
        return boxes_list[0], scores_list[0], labels_list[0]

    d1 = ([[-5, 0, 700, 640]], [0.9], [0])
    d2 = ([[0, 0, 10, 10]], [0.5], [0])
    fuse_two_detectors(d1, d2, 640, spy)
    assert seen["boxes"][0].min() >= 0.0 and seen["boxes"][0].max() <= 1.0
