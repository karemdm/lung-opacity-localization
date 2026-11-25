import numpy as np

from lung_utils.dicom import equalize_hist_uint16, normalize_to_uint16, to_uint8


def _reference_equalize(img):
    """Per-pixel version used by the original notebook."""
    hist = np.bincount(img.flatten(), minlength=2**16) / img.size
    transform_map = np.floor((2**16 - 1) * np.cumsum(hist)).astype(np.uint16)
    return np.reshape(np.asarray([transform_map[p] for p in list(img.flatten())]), img.shape)


def test_normalize_full_range():
    out = normalize_to_uint16(np.array([[100, 200], [300, 500]]))
    assert out.dtype == np.uint16
    assert out.min() == 0 and out.max() == 65535


def test_normalize_monochrome1_inverts():
    data = np.array([[0, 10], [20, 40]])
    plain = normalize_to_uint16(data)
    inverted = normalize_to_uint16(data, monochrome1=True)
    assert inverted[0, 0] == plain.max()
    assert inverted[1, 1] == plain.min()


def test_normalize_constant_image_has_no_nan():
    out = normalize_to_uint16(np.full((4, 4), 7))
    assert out.dtype == np.uint16 and not out.any()


def test_normalize_handles_float_input_from_voi_lut():
    out = normalize_to_uint16(np.array([[0.0, 0.5], [1.0, 0.25]]))
    assert out.max() == 65535


def test_equalize_matches_reference_loop():
    rng = np.random.RandomState(0)
    img = rng.randint(0, 65536, size=(16, 16)).astype(np.uint16)
    assert np.array_equal(equalize_hist_uint16(img), _reference_equalize(img))


def test_equalize_constant_image():
    img = np.full((4, 4), 1000, dtype=np.uint16)
    assert np.array_equal(equalize_hist_uint16(img), _reference_equalize(img))


def test_to_uint8_range_and_constant():
    out = to_uint8(np.array([[0, 32768], [65535, 16384]], dtype=np.uint16))
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    assert not to_uint8(np.ones((3, 3))).any()
