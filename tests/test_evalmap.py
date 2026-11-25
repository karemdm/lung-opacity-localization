import numpy as np
import pytest

from lung_utils.evalmap import (
    average_precision,
    format_detection,
    iou_voc,
    nms_overlap,
    voc_ap,
)


def _old_string_replace_format(row):
    """The notebook's formatting: integer-ise then patch confidences with str.replace."""
    result = " ".join(str(int(v)) for v in row)
    for i in range(0, 100):
        result = result.replace(" " + str(i) + " ", " 0." + str(i) + " ")
    return result


def test_iou_identical_and_disjoint():
    assert iou_voc((0, 0, 9, 9), (0, 0, 9, 9)) == pytest.approx(1.0)
    assert iou_voc((0, 0, 9, 9), (20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    assert iou_voc((0, 0, 9, 9), (5, 0, 14, 9)) == pytest.approx(50 / 150)


def test_voc_ap_perfect_and_empty():
    assert voc_ap([1.0], [1.0]) == pytest.approx(1.0)
    assert voc_ap([], []) == 0.0


def test_voc_ap_does_not_modify_inputs():
    rec, prec = [0.5, 1.0], [1.0, 0.5]
    voc_ap(rec, prec)
    assert rec == [0.5, 1.0] and prec == [1.0, 0.5]


def test_average_precision_perfect():
    gt = {"a": [(0, 0, 9, 9)], "b": [(0, 0, 19, 19)]}
    dets = [("a", 0.9, (0, 0, 9, 9)), ("b", 0.8, (0, 0, 19, 19))]
    assert average_precision(dets, gt, 0.5) == pytest.approx(1.0)


def test_average_precision_duplicate_is_false_positive():
    gt = {"a": [(0, 0, 9, 9)]}
    dets = [("a", 0.9, (0, 0, 9, 9)), ("a", 0.8, (0, 0, 9, 9))]
    assert average_precision(dets, gt, 0.5) == pytest.approx(1.0)  # FP after full recall
    dets_fp_first = [("a", 0.9, (50, 50, 60, 60)), ("a", 0.8, (0, 0, 9, 9))]
    assert average_precision(dets_fp_first, gt, 0.5) == pytest.approx(0.5)


def test_average_precision_threshold_matters():
    gt = {"a": [(0, 0, 99, 99)]}
    dets = [("a", 0.9, (0, 0, 99, 49))]  # IoU 0.5
    assert average_precision(dets, gt, 0.45) == pytest.approx(1.0)
    assert average_precision(dets, gt, 0.6) == 0.0


def test_average_precision_no_gt_or_no_detections():
    assert average_precision([("a", 1.0, (0, 0, 1, 1))], {}, 0.5) == 0.0
    assert average_precision([], {"a": [(0, 0, 9, 9)]}, 0.5) == 0.0


def test_nms_overlap_suppresses_contained_box():
    rows = np.array([[0, 0.9, 0, 0, 99, 99], [0, 0.8, 10, 10, 30, 30], [0, 0.7, 200, 200, 250, 250]])
    kept = nms_overlap(rows, 0.5)
    assert kept[:, 1].tolist() == [0.9, 0.7]


def test_nms_overlap_empty():
    assert nms_overlap(np.empty((0, 6)), 0.5).shape == (0, 6)


def test_old_formatting_corrupts_small_coordinates():
    row = [0, 0.85, 50, 20, 300, 400]
    assert _old_string_replace_format([0, 85, 50, 20, 300, 400]) == "0 0.85 0.50 0.20 300 400"
    assert format_detection(row) == "0 0.8500 50 20 300 400"


def test_format_detection_roundtrip_values():
    parts = format_detection([1, 0.0123, 0, 5, 640, 640]).split()
    assert parts == ["1", "0.0123", "0", "5", "640", "640"]
