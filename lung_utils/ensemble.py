"""Box-fusion helper for the two-detector ensemble (YOLOv5 + YOLOX)."""

from typing import Callable, List, Sequence, Tuple

import numpy as np

Detections = Tuple[List[List[float]], List[float], List[float]]


def fuse_two_detectors(
    first: Detections,
    second: Detections,
    size: int,
    fuse: Callable[..., Tuple[Sequence, Sequence, Sequence]],
) -> Detections:
    """Fuse the boxes of two detectors, keeping one detector's boxes when the other is empty.

    Args:
        first: (boxes, scores, labels) of detector 1; boxes are (x1, y1, x2, y2) pixels.
        second: Same for detector 2.
        size: Square image side in pixels, used to normalise boxes to 0-1 for the fusion.
        fuse: Callable like ``ensemble_boxes.weighted_boxes_fusion`` taking
            (boxes_list, scores_list, labels_list) with normalised boxes.

    Returns:
        (boxes, scores, labels) with boxes in pixels. If one detector has no boxes the other
        detector's boxes are returned unchanged; if both are empty the result is empty.
    """
    if not first[0] and not second[0]:
        return [], [], []
    if not first[0]:
        return [list(b) for b in second[0]], list(second[1]), list(second[2])
    if not second[0]:
        return [list(b) for b in first[0]], list(first[1]), list(first[2])
    norm = [np.clip(np.asarray(d[0], dtype=float) / size, 0.0, 1.0) for d in (first, second)]
    boxes, scores, labels = fuse(
        norm, [list(first[1]), list(second[1])], [list(first[2]), list(second[2])]
    )
    return (np.asarray(boxes) * size).tolist(), list(scores), list(labels)
