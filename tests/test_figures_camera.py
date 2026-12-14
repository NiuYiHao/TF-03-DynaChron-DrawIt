"""Shared orthographic view for aligned C-alpha trajectories."""

import numpy as np
import pytest

from src.figures.camera import _camera_basis, common_view


FIRST = np.array([True, True, False])
SECOND = ~FIRST


@pytest.mark.parametrize("points", [
    [[0, -1, 0], [0, 1, 0], [0, 0, 0]],  # coincident domain centers
    [[-1, -2, -3], [1, 2, 3], [2, 4, 6]],  # collinear
    [[0, 0, 0]] * 3,  # both fallbacks
    [[1, 0, 3], [2, -1, 6], [4, 5, 2]],
])
def test_basis_and_fallbacks(points):
    frame = np.array(points, dtype=float)
    origin, basis = _camera_basis(frame, FIRST, SECOND)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(basis), 1., atol=1e-12)
    up = basis[:, 1]
    assert up[np.argmax(abs(up))] > 0
    projected, limit = common_view(frame[None], FIRST, SECOND)
    assert np.isfinite(projected).all() and np.isfinite(limit)
    np.testing.assert_allclose(projected[0] @ basis.T + origin, frame, atol=1e-12)
    if np.array_equal(frame[2], origin):
        np.testing.assert_array_equal(basis, np.eye(3))


def test_later_frames_move_in_fixed_axes_and_depth_does_not_set_limit():
    frame = np.array([[2, 1, 4], [2, 5, 4], [5, 3, 4]])
    xyz = np.stack([frame, frame + [-12, 2, 500]])
    xyz[1, 2] = [-9, 7, 504]
    projected, limit = common_view(xyz, FIRST, SECOND)
    np.testing.assert_allclose(projected, xyz - [2, 3, 4])
    assert limit == pytest.approx(1.06 * 12)


def test_small_center_offset_uses_x_and_minimum_limit():
    xyz = np.array([[[0., 0., 0.], [0., 0., 0.], [0., 1e-9, 0.]]])
    projected, limit = common_view(xyz, FIRST, SECOND)
    np.testing.assert_array_equal(projected, xyz)
    assert limit == 1.


@pytest.mark.parametrize("xyz,mask", [
    (np.empty((0, 3, 3)), FIRST),
    (np.ones((3, 3)), FIRST),
    (np.full((1, 3, 3), np.nan), FIRST),
    (np.zeros((1, 3, 3)), [True, False]),
    (np.zeros((1, 3, 3)), [1, 1, 0]),
    (np.zeros((1, 3, 3)), [False] * 3),
    (np.zeros((1, 3, 3)), SECOND),
])
def test_bad_input(xyz, mask):
    with pytest.raises(ValueError):
        common_view(xyz, mask, SECOND)
