"""Bounding-box format conversions used by the dataset and evaluation notebooks.

Formats:
    xywh   Kaggle ``boxes`` column: x_min, y_min, width, height (pixels).
    xyxy   Pascal VOC: x_min, y_min, x_max, y_max (pixels).
    yolo   x_center, y_center, width, height, normalised to 0-1.
"""

from typing import Dict, List, Tuple

import numpy as np

Box = Tuple[float, float, float, float]


def string2boxes(string: str) -> List[Dict[str, float]]:
    """Parse a Kaggle ``label`` string into a list of boxes.

    Args:
        string: Text such as ``"opacity 1 x1 y1 x2 y2 opacity 1 ..."`` or ``"none 1 0 0 1 1"``.
            ``None`` and NaN are treated as "no boxes".

    Returns:
        One dict per box with the keys class, conf, x1, y1, x2, y2. Empty for "none".
    """
    if not isinstance(string, str):
        return []
    tokens = string.split()
    if not tokens or tokens[0].lower() == "none":
        return []
    return [
        {
            "class": tokens[i],
            "conf": float(tokens[i + 1]),
            "x1": float(tokens[i + 2]),
            "y1": float(tokens[i + 3]),
            "x2": float(tokens[i + 4]),
            "y2": float(tokens[i + 5]),
        }
        for i in range(0, len(tokens) - 5, 6)
    ]


def xywh_to_xyxy(box: Box) -> Box:
    """Convert (x, y, width, height) to (x_min, y_min, x_max, y_max).

    Args:
        box: Box in xywh pixels.

    Returns:
        Box in xyxy pixels.
    """
    x, y, w, h = box
    return (x, y, x + w, y + h)


def scale_xyxy(box: Box, src_size: Tuple[int, int], dst_size: Tuple[int, int]) -> Box:
    """Rescale an xyxy box between two image sizes (independent x and y ratios).

    Args:
        box: (x_min, y_min, x_max, y_max) in the source image.
        src_size: Source image (width, height).
        dst_size: Destination image (width, height).

    Returns:
        The box in destination pixels.

    Raises:
        ValueError: If a source dimension is not positive.
    """
    sw, sh = src_size
    dw, dh = dst_size
    if sw <= 0 or sh <= 0:
        raise ValueError("source size must be positive")
    rx, ry = dw / sw, dh / sh
    return (box[0] * rx, box[1] * ry, box[2] * rx, box[3] * ry)


def clip_xyxy(box: Box, width: int, height: int) -> Box:
    """Clip an xyxy box to the image area [0, width] x [0, height].

    Args:
        box: Box in xyxy pixels.
        width: Image width.
        height: Image height.

    Returns:
        The clipped box.
    """
    x1, y1, x2, y2 = box
    return (
        min(max(x1, 0), width),
        min(max(y1, 0), height),
        min(max(x2, 0), width),
        min(max(y2, 0), height),
    )


def xyxy_to_yolo(box: Box, width: int, height: int) -> Box:
    """Convert an xyxy pixel box to normalised YOLO (xc, yc, w, h).

    Args:
        box: Box in xyxy pixels.
        width: Image width.
        height: Image height.

    Returns:
        Normalised (x_center, y_center, width, height).

    Raises:
        ValueError: If the image size is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    x1, y1, x2, y2 = box
    return (
        (x1 + x2) / 2.0 / width,
        (y1 + y2) / 2.0 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def yolo_to_xyxy(height: int, width: int, boxes: np.ndarray) -> np.ndarray:
    """Convert normalised YOLO boxes to xyxy pixels (same argument order as the notebooks).

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        boxes: Array (N, 4) of (x_center, y_center, w, h), values in 0-1.

    Returns:
        Float array (N, 4) of (x_min, y_min, x_max, y_max). The input is not modified.
    """
    out = np.asarray(boxes, dtype=float).copy().reshape(-1, 4)
    out[:, [0, 2]] *= width
    out[:, [1, 3]] *= height
    out[:, 0] -= out[:, 2] / 2
    out[:, 1] -= out[:, 3] / 2
    out[:, 2] += out[:, 0]
    out[:, 3] += out[:, 1]
    return out
