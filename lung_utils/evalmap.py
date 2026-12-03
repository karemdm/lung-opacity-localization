"""Evaluation helpers matching the mAP code in Detector/Ensemble/Test_Evaluation.ipynb."""

from typing import Dict, List, Sequence, Tuple

import numpy as np

PixelBox = Sequence[float]


def iou_voc(a: PixelBox, b: PixelBox) -> float:
    """IoU with the VOC "+1 pixel" convention used by the notebook's mAP code.

    Args:
        a: (x_min, y_min, x_max, y_max) in pixels.
        b: (x_min, y_min, x_max, y_max) in pixels.

    Returns:
        Intersection over union, 0.0 when the boxes do not overlap.
    """
    iw = min(a[2], b[2]) - max(a[0], b[0]) + 1
    ih = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter
    return inter / union


def voc_ap(rec: Sequence[float], prec: Sequence[float]) -> float:
    """Area under the precision-recall curve (VOC2012, all points).

    Args:
        rec: Recall values, non-decreasing.
        prec: Precision values, same length as ``rec``.

    Returns:
        Average precision in 0-1. The inputs are not modified.
    """
    mrec = [0.0] + list(rec) + [1.0]
    mpre = [0.0] + list(prec) + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return sum((mrec[i] - mrec[i - 1]) * mpre[i] for i in range(1, len(mrec)) if mrec[i] != mrec[i - 1])


def average_precision(
    detections: List[Tuple[str, float, PixelBox]],
    ground_truth: Dict[str, List[PixelBox]],
    min_overlap: float = 0.5,
) -> float:
    """AP for one class using greedy matching by decreasing confidence.

    Args:
        detections: (image_id, confidence, box) tuples of this class.
        ground_truth: Mapping image_id -> list of ground-truth boxes of this class.
        min_overlap: IoU needed for a true positive.

    Returns:
        Average precision in 0-1; 0.0 when there is no ground truth.
    """
    n_gt = sum(len(v) for v in ground_truth.values())
    if n_gt == 0:
        return 0.0
    used = {k: [False] * len(v) for k, v in ground_truth.items()}
    tp, fp = [], []
    for image_id, _, box in sorted(detections, key=lambda d: d[1], reverse=True):
        best, best_j = -1.0, -1
        for j, gt in enumerate(ground_truth.get(image_id, [])):
            overlap = iou_voc(box, gt)
            if overlap > best:
                best, best_j = overlap, j
        if best >= min_overlap and not used[image_id][best_j]:
            used[image_id][best_j] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    rec = (tp_c / n_gt).tolist()
    prec = (tp_c / np.maximum(tp_c + fp_c, 1)).tolist()
    return voc_ap(rec, prec)


def nms_overlap(rows: np.ndarray, thresh: float) -> np.ndarray:
    """Non-maximum suppression used by the notebook (overlap / area of the other box).

    Note that this is not IoU: the intersection is divided by the area of the lower-scored
    box, so a small box inside a large one is suppressed. It is also class-agnostic.

    Args:
        rows: Array (N, 6) of (class, confidence, x1, y1, x2, y2).
        thresh: Suppression threshold on the overlap ratio.

    Returns:
        Array of the kept rows, highest confidence first.
    """
    rows = np.asarray(rows, dtype=float).reshape(-1, 6)
    if len(rows) == 0:
        return rows
    x1, y1, x2, y2 = rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(rows[:, 1])
    pick = []
    while len(idxs) > 0:
        i = idxs[-1]
        pick.append(i)
        rest = idxs[:-1]
        w = np.maximum(0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
        h = np.maximum(0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
        overlap = (w * h) / area[rest]
        idxs = rest[overlap <= thresh]
    return rows[pick]


def format_detection(row: Sequence[float]) -> str:
    """Format one detection as ``class confidence x1 y1 x2 y2`` for the mAP reader.

    Args:
        row: (class, confidence, x1, y1, x2, y2).

    Returns:
        Text line with an integer class, confidence with 4 decimals and integer pixel coordinates.
    """
    cls, conf, x1, y1, x2, y2 = row
    return "%d %.4f %d %d %d %d" % (cls, conf, x1, y1, x2, y2)
