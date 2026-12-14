"""Numerical contract of the single-pose NP5 projector."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from src.analysis.projection import (
    _rasterize,
    make_bank,
    make_views,
    project,
    reproject,
)


def test_bilinear_accumulation_and_depth():
    points = np.array([[0.75, -0.25, 10], [0.75, -0.25, -10]])
    image = _rasterize(points, 1.0)
    expected = np.zeros((64, 64), dtype=np.float32)
    expected[31:33, 32:34] = [[1.125, 0.375], [0.375, 0.125]]
    assert image.dtype == np.float32
    np.testing.assert_array_equal(image, expected)


def test_edges_drop_partial_weights_without_wrapping_or_rescaling():
    xyz = np.array([[-32, -32, 0], [32, 32, 0], [100, 0, 0]])
    expected = np.zeros((64, 64))
    expected[0, 0] = expected[-1, -1] = 0.25
    np.testing.assert_array_equal(_rasterize(xyz, 1), expected)


def test_rotation_then_fractional_pixel_shift():
    model = np.array([[2, 4, 0], [0, -2, 1]])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    actual = reproject(model, rotation, np.array([0.25, -0.5]), 2.0)
    expected = project(np.array([[-3.5, 1, 0], [2.5, -1, 1]]), 2.0)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_notebook_precision_and_cc(dtype):
    # Independent reference: all points are interior, with non-integer positions.
    xyz = np.random.default_rng(43).uniform(-40, 40, (414, 3)).astype(dtype)
    pixels = xyz[:, :2] / 2.7090114 + 31.5
    base = np.floor(pixels).astype(int)
    fx, fy = (pixels - base).T
    raster = np.zeros((64, 64), dtype=np.float32)
    for dx, dy, weights in (
        (0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy), (1, 1, fx * fy),
    ):
        np.add.at(raster, (base[:, 1] + dy, base[:, 0] + dx), weights)
    np.testing.assert_array_equal(_rasterize(xyz, 2.7090114), raster)
    y, x = np.mgrid[:64, :64]
    window = np.exp(-((x - 31.5)**2 + (y - 31.5)**2)**2 / (2 * 25**4))
    blurred = gaussian_filter(raster, 1.0)
    fit = (gaussian_filter(blurred, 1.2) - gaussian_filter(blurred, 8)) * window
    fit -= fit.mean()
    expected = fit / (np.linalg.norm(fit) + 1e-12)
    actual = project(xyz, 2.7090114)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)
    target = np.flipud(expected)
    assert abs(np.sum(actual * target) - np.sum(expected * target)) <= 1e-8


def test_reproject_forwards_filter_parameters():
    xyz = np.array([[0.0, 0.5, 0.0]])
    options = {"blur_sigma": 0.5, "sigma_small": 1, "sigma_large": 5, "window_radius": 12, "epsilon": 0.1}
    result = reproject(xyz, np.eye(3), np.zeros(2), 1, **options)
    np.testing.assert_array_equal(result, project(xyz, 1, **options))
    assert not np.array_equal(result, project(xyz, 1))


def test_all_points_outside_rejects_zero_norm():
    with pytest.raises(ValueError, match="non-zero L2 norm"):
        project(np.array([[1000.0, -1000.0, 0]]), 1)


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan])
def test_invalid_pixel_scale(scale):
    with pytest.raises(ValueError, match="pixel_a"):
        project(np.zeros((1, 3)), scale)


@pytest.mark.parametrize("xyz", [np.empty((0, 3)), np.zeros((1, 2)), np.full((1, 3), np.nan)])
def test_invalid_coordinates(xyz):
    with pytest.raises(ValueError, match="coordinate|finite"):
        project(xyz, 1)


def test_invalid_pose_shape():
    with pytest.raises(ValueError, match="rotation"):
        reproject(np.eye(3), np.eye(2), np.zeros(2), 1)


def test_shared_views_match_notebook_sequence():
    views = make_views()
    assert views.shape == (384, 3, 3)
    np.testing.assert_array_equal(views, Rotation.random(384, random_state=43).as_matrix())
    np.testing.assert_array_equal(views, make_views())
    assert not np.array_equal(views, make_views(seed=44))
    products = views @ views.transpose(0, 2, 1)
    np.testing.assert_allclose(products, np.broadcast_to(np.eye(3), products.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(views), 1, rtol=0, atol=1e-12)


@pytest.mark.parametrize("count,seed", [(0, 43), (True, 43), (2.5, 43), (1, -1), (1, None)])
def test_invalid_view_settings(count, seed):
    with pytest.raises(ValueError):
        make_views(count, seed)


def test_bank_order_precision_and_repeatability():
    models = np.random.default_rng(5).normal(size=(3, 12, 3)) * 10
    views = make_views(4)
    bank = make_bank(models, views, 2.7, window_radius=17)
    assert bank.shape == (3, 4, 4096)
    assert bank.dtype == np.float32
    assert bank.nbytes == 3 * 4 * 4096 * 4
    for k, model in enumerate(models):
        for j, view in enumerate(views):
            expected = project(model @ view.T, 2.7, window_radius=17)
            np.testing.assert_array_equal(bank[k, j].reshape(64, 64), expected.astype(np.float32))
    np.testing.assert_array_equal(bank, make_bank(models, make_views(4), 2.7, window_radius=17))


@pytest.mark.parametrize("view", [np.diag([1, 1, -1]), np.diag([2, 1, 1]), np.full((3, 3), np.nan)])
def test_invalid_bank_rotations(view):
    with pytest.raises(ValueError, match="orthogonal"):
        make_bank(np.ones((1, 3, 3)), view[None], 1)


def test_empty_bank_inputs():
    with pytest.raises(ValueError, match="models"):
        make_bank(np.empty((0, 3, 3)), make_views(1), 1)
    with pytest.raises(ValueError, match="views"):
        make_bank(np.ones((1, 3, 3)), np.empty((0, 3, 3)), 1)
