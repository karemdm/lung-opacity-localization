"""Pixel-level helpers for DICOM-derived arrays (pure NumPy, no pydicom import)."""

import numpy as np


def normalize_to_uint16(data: np.ndarray, monochrome1: bool = False) -> np.ndarray:
    """Scale an image to the full uint16 range, inverting MONOCHROME1 data.

    Args:
        data: 2-D array of raw or VOI-LUT-transformed pixel values.
        monochrome1: True when PhotometricInterpretation is MONOCHROME1 (low value = white).

    Returns:
        uint16 image in 0-65535. A constant image becomes all zeros instead of NaN.
    """
    arr = np.asarray(data, dtype=np.float64)
    if monochrome1:
        arr = arr.max() - arr
    arr = arr - arr.min()
    peak = arr.max()
    if peak == 0:
        return np.zeros(arr.shape, dtype=np.uint16)
    return (arr / peak * (2**16 - 1)).astype(np.uint16)


def equalize_hist_uint16(img: np.ndarray) -> np.ndarray:
    """Histogram-equalise a uint16 image with a lookup table (vectorised).

    Args:
        img: 2-D uint16 array.

    Returns:
        uint16 array of the same shape, identical to the per-pixel loop in the notebook.
    """
    img = np.asarray(img)
    hist = np.bincount(img.ravel(), minlength=2**16) / img.size
    transform_map = np.floor((2**16 - 1) * np.cumsum(hist)).astype(np.uint16)
    return transform_map[img]


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Min-max scale any numeric image to uint8.

    Args:
        img: Array of any numeric dtype.

    Returns:
        uint8 array in 0-255. A constant image becomes all zeros instead of NaN.
    """
    arr = np.asarray(img, dtype=np.float64)
    arr = arr - arr.min()
    peak = arr.max()
    if peak == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return (arr / peak * 255).astype(np.uint8)
