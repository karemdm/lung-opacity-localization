import numpy as np
import pytest

from lung_utils.boxes import (
    clip_xyxy,
    scale_xyxy,
    string2boxes,
    xywh_to_xyxy,
    xyxy_to_yolo,
    yolo_to_xyxy,
)


def test_string2boxes_none_and_missing():
    assert string2boxes("none 1 0 0 1 1") == []
    assert string2boxes(float("nan")) == []
    assert string2boxes(None) == []
    assert string2boxes("") == []


def test_string2boxes_two_boxes():
    boxes = string2boxes("opacity 1 10 20 30 40 opacity 0.5 1 2 3 4")
    assert len(boxes) == 2
    assert boxes[0] == {"class": "opacity", "conf": 1.0, "x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0}
    assert boxes[1]["conf"] == 0.5


def test_string2boxes_ignores_truncated_tail():
    assert len(string2boxes("opacity 1 10 20 30 40 opacity 1 5")) == 1


def test_xywh_to_xyxy():
    assert xywh_to_xyxy((789, 582, 1027, 1918)) == (789, 582, 1816, 2500)


def test_scale_xyxy_non_square_to_square():
    out = scale_xyxy((789, 582, 1816, 2500), (4256, 3488), (640, 640))
    assert out[0] == pytest.approx(789 * 640 / 4256)
    assert out[1] == pytest.approx(582 * 640 / 3488)
    assert out[2] == pytest.approx(1816 * 640 / 4256)
    assert out[3] == pytest.approx(2500 * 640 / 3488)


def test_scale_xyxy_rejects_zero_size():
    with pytest.raises(ValueError):
        scale_xyxy((0, 0, 1, 1), (0, 10), (640, 640))


def test_clip_xyxy():
    assert clip_xyxy((-4, 10, 700, 650), 640, 640) == (0, 10, 640, 640)


def test_yolo_round_trip():
    box = (100.0, 50.0, 300.0, 250.0)
    yolo = xyxy_to_yolo(box, 640, 640)
    assert yolo == pytest.approx((0.3125, 0.234375, 0.3125, 0.3125))
    back = yolo_to_xyxy(640, 640, np.array([yolo]))
    assert back[0] == pytest.approx(box)


def test_yolo_to_xyxy_non_square_uses_correct_axes():
    out = yolo_to_xyxy(100, 200, np.array([[0.5, 0.5, 0.5, 0.5]]))
    assert out[0] == pytest.approx([50, 25, 150, 75])


def test_yolo_to_xyxy_does_not_modify_input():
    src = np.array([[0.5, 0.5, 0.2, 0.2]])
    before = src.copy()
    yolo_to_xyxy(640, 640, src)
    assert np.array_equal(src, before)


def test_yolo_to_xyxy_accepts_integer_input():
    out = yolo_to_xyxy(10, 10, np.array([[1, 1, 0, 0]]))
    assert out[0] == pytest.approx([10, 10, 10, 10])


def test_xyxy_to_yolo_rejects_zero_size():
    with pytest.raises(ValueError):
        xyxy_to_yolo((0, 0, 1, 1), 0, 640)
