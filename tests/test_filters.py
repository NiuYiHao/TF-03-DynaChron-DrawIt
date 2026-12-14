"""Compare the shared filters with the original equations in Notebook 01."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src.filters import apply_dog_filter, make_super_gaussian_window, normalize_target


@pytest.mark.parametrize("size", [63, 64])
def test_window_symmetry(size):
    window = make_super_gaussian_window(size, 25)
    assert window.shape == (size, size)
    np.testing.assert_array_equal(window, window[::-1])
    np.testing.assert_array_equal(window, window[:, ::-1])
    if size % 2:
        assert window[size // 2, size // 2] == 1


@pytest.mark.parametrize("pattern", ["edge", "ramp", "noise"])
def test_matches_notebook_equations(pattern):
    y, x = np.mgrid[:64, :64]
    if pattern == "edge":
        crop = np.zeros((64, 64))
        crop[0, 1] = 255
    elif pattern == "ramp":
        crop = x + 2.0 * y
    else:
        crop = np.random.default_rng(42).uniform(0, 255, (64, 64))

    # Independent reference with the original constants and operation order.
    reference = np.exp(-((x - 31.5)**2 + (y - 31.5)**2)**2 / (2 * 25**4))
    fit = (gaussian_filter(-crop, 1.2) - gaussian_filter(-crop, 8)) * reference
    window = make_super_gaussian_window(64, 25.0)
    filtered = apply_dog_filter(-crop, 1.2, 8.0, window)
    np.testing.assert_array_equal(window, reference)
    np.testing.assert_array_equal(filtered, fit)

    target = normalize_target(filtered)
    np.testing.assert_array_equal(filtered, fit)
    fit -= fit.mean()
    np.testing.assert_array_equal(target, fit / (np.linalg.norm(fit) + 1e-12))
    assert abs(target.mean()) <= 1e-7
    assert abs(np.linalg.norm(target) - 1) <= 1e-6


def test_normalization_uses_supplied_epsilon():
    image = np.array([[1, 3], [3, 1]])
    np.testing.assert_array_equal(normalize_target(image, 2), (image - 2) / 4)


def test_zero_norm_is_rejected():
    with pytest.raises(ValueError, match="non-zero L2 norm"):
        normalize_target(np.full((64, 64), 7.0))


def test_mismatched_window_cannot_broadcast():
    with pytest.raises(ValueError, match="matching 2D shapes"):
        apply_dog_filter(np.ones((64, 64)), 1.2, 8, np.ones((1, 64)))


def test_invalid_parameters():
    with pytest.raises(ValueError, match="radius"):
        make_super_gaussian_window(64, 0)
    with pytest.raises(ValueError, match="sigma_small"):
        apply_dog_filter(np.eye(3), 8, 1.2, np.eye(3))
    with pytest.raises(ValueError, match="Epsilon"):
        normalize_target(np.eye(3), -1)
