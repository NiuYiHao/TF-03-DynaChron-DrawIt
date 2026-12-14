"""Tests for experimental image preprocessing."""

import numpy as np
import pytest
from PIL import Image

from src.filters import apply_dog_filter, make_super_gaussian_window, normalize_target
from src.preprocessing import (
    FrameResult,
    binarize_mask,
    compute_centroid,
    crop_centered,
    load_and_preprocess_frame,
    load_grayscale,
    prepare_target,
    preprocess_frame,
)


def test_load_grayscale_preserves_intensities_and_shape(tmp_path):
    pixels = np.array([[0, 1, 127], [128, 254, 255]], dtype=np.uint8)
    path = tmp_path / "00000.png"
    Image.fromarray(pixels).save(path)

    result = load_grayscale(path)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, pixels)


def test_load_grayscale_converts_rgb(tmp_path):
    path = tmp_path / "rgb.png"
    Image.fromarray(np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)).save(path)

    result = load_grayscale(str(path))
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [[76, 150, 29]])


def test_load_grayscale_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_grayscale(tmp_path / "missing.png")


def test_binarize_mask_matches_notebook_threshold(tmp_path):
    pixels = np.array([[0, 126, 127], [128, 129, 255]], dtype=np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(pixels).save(path)
    grayscale = load_grayscale(path)

    mask = binarize_mask(grayscale, (2, 3))
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [[False, False, False], [True, True, True]])
    np.testing.assert_array_equal(grayscale, pixels)


def test_binarize_mask_custom_threshold():
    pixels = np.array([[127, 128, 129]])
    mask = binarize_mask(pixels, (1, 3), threshold=128)
    np.testing.assert_array_equal(mask, [[False, False, True]])


@pytest.mark.parametrize("shape", [(3, 2), (2, 3, 1)])
def test_binarize_mask_rejects_wrong_shape(shape):
    with pytest.raises(ValueError, match="image shape"):
        binarize_mask(np.zeros(shape), (2, 3))


@pytest.mark.parametrize(
    "pixels, missing",
    [([[0, 127]], "foreground"), ([[128, 255]], "background")],
)
def test_binarize_mask_requires_both_classes(pixels, missing):
    with pytest.raises(ValueError, match=missing):
        binarize_mask(np.array(pixels), (1, 2))


def test_compute_centroid_returns_xy_at_image_edge():
    mask = np.zeros((3, 5), dtype=bool)
    mask[0, 4] = True
    assert compute_centroid(mask) == (4.0, 0.0)


def test_compute_centroid_preserves_fractional_coordinates():
    pixels = np.array([[0, 128, 0, 255], [127, 0, 0, 200]])
    mask = binarize_mask(pixels, pixels.shape)
    assert compute_centroid(mask) == (7 / 3, 1 / 3)


def test_compute_centroid_rejects_no_foreground():
    with pytest.raises(ValueError, match="no foreground"):
        compute_centroid(np.zeros((2, 3), dtype=bool))


@pytest.mark.parametrize("mask", [np.ones((2, 3, 1), dtype=bool), np.eye(3)])
def test_compute_centroid_requires_binary_2d_input(mask):
    with pytest.raises(ValueError, match="2D boolean"):
        compute_centroid(mask)


def test_crop_centered_integer_grid():
    image = np.arange(48).reshape(6, 8)
    crop = crop_centered(image, (5, 2), size=3)
    np.testing.assert_array_equal(crop, image[1:4, 4:7])


def test_crop_centered_subpixel_ramp():
    y, x = np.mgrid[:80, :90]
    crop = crop_centered(10 * y + x, (42.25, 36.5))
    assert crop.shape == (64, 64)
    assert crop.dtype == np.float64
    # Top-left sample is at (10.75, 5.0) on the linear ramp.
    np.testing.assert_array_equal(crop, 60.75 + 10 * y[:64, :64] + x[:64, :64])


def test_crop_centered_bilinear_weights():
    image = np.array([[0, 0], [0, 100]], dtype=np.uint8)
    np.testing.assert_array_equal(crop_centered(image, (0.25, 0.5), 1), [[12.5]])


def test_crop_centered_reflects_beyond_corner():
    image = np.arange(9).reshape(3, 3)
    indices = [1, 0, 0, 1, 2]
    np.testing.assert_array_equal(
        crop_centered(image, (0, 0), 5), image[np.ix_(indices, indices)]
    )


@pytest.mark.parametrize("size", [0, -1, 2.5])
def test_crop_centered_invalid_size(size):
    with pytest.raises(ValueError, match="positive integer"):
        crop_centered(np.eye(3), (1, 1), size)


def test_crop_centered_nonfinite_center():
    with pytest.raises(ValueError, match="finite"):
        crop_centered(np.eye(3), (np.nan, 1))


@pytest.mark.parametrize("shape", [(0, 3), (3, 3, 1)])
def test_crop_centered_invalid_image(shape):
    with pytest.raises(ValueError, match="non-empty 2D"):
        crop_centered(np.zeros(shape), (1, 1))


def test_prepare_target_inverts_experimental_crop_without_mutating_it():
    crop = np.zeros((64, 64), dtype=np.uint8)
    crop[31, 32] = 255
    original = crop.copy()
    target = prepare_target(crop)
    assert target.dtype == np.float64
    assert target.shape == crop.shape
    assert target[31, 32] < 0
    assert abs(target.mean()) <= 1e-7
    assert abs(np.linalg.norm(target) - 1) <= 1e-6
    np.testing.assert_array_equal(crop, original)


def test_prepare_target_forwards_filter_and_normalization_parameters():
    crop = np.arange(256, dtype=np.float64).reshape(16, 16)
    window = make_super_gaussian_window(16, 5)
    expected = normalize_target(apply_dog_filter(-crop, 0.8, 3, window), 0.25)
    actual = prepare_target(
        crop, sigma_small=0.8, sigma_large=3, window_radius=5, epsilon=0.25
    )
    np.testing.assert_array_equal(actual, expected)


def test_prepare_target_rejects_zero_norm():
    with pytest.raises(ValueError, match="non-zero L2 norm"):
        prepare_target(np.zeros((64, 64)))


@pytest.mark.parametrize("shape", [(0, 0), (32, 64), (64, 64, 1)])
def test_prepare_target_invalid_shape(shape):
    with pytest.raises(ValueError, match="square 2D crop"):
        prepare_target(np.zeros(shape))


def test_preprocess_frame_returns_all_fields():
    image = np.arange(80 * 90).reshape(80, 90)
    mask = np.zeros_like(image)
    mask[35, 42:44] = 255
    result = preprocess_frame(image, mask)
    assert isinstance(result, FrameResult)
    assert result.image.dtype == np.float64
    assert result.mask.dtype == np.bool_
    np.testing.assert_array_equal(result.image, image)
    np.testing.assert_array_equal(result.mask, mask > 127)
    assert result.center_xy == (42.5, 35.0)
    expected = crop_centered(image, (42.5, 35.0))
    np.testing.assert_array_equal(result.crop, expected)
    np.testing.assert_array_equal(result.target, prepare_target(expected))


def test_load_and_preprocess_frame_uses_config(tmp_path):
    config = {
        "paths": {"raw_data": tmp_path},
        "dataset": {
            "image_dir": "images", "image_pattern": "{frame:05d}.png",
            "mask_dir": "masks", "mask_pattern": "mask_{frame}.png",
        },
        "preprocessing": {
            "mask_threshold": 90, "crop_size": 4,
            "interpolation_order": 0, "boundary_mode": "nearest",
            "filter": {"sigma_small": 0.5, "sigma_large": 2, "window_radius": 3},
            "normalization": {"epsilon": 0.1},
        },
    }
    image = np.arange(36, dtype=np.uint8).reshape(6, 6)
    mask = np.zeros_like(image)
    mask[0, 1] = 100
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(image).save(tmp_path / "images/00075.png")
    mask_path = tmp_path / "masks/mask_75.png"
    Image.fromarray(mask).save(mask_path)

    result = load_and_preprocess_frame(75, config)
    assert isinstance(result, FrameResult)
    assert result.center_xy == (1.0, 0.0)
    crop = crop_centered(image, (1, 0), 4, interpolation_order=0, boundary_mode="nearest")
    np.testing.assert_array_equal(result.crop, crop)
    target = prepare_target(crop, sigma_small=0.5, sigma_large=2, window_radius=3, epsilon=0.1)
    np.testing.assert_array_equal(result.target, target)

    Image.fromarray(np.zeros_like(mask)).save(mask_path)
    with pytest.raises(ValueError, match="Frame 75: .*foreground"):
        load_and_preprocess_frame(75, config)
