"""Single-frame geometry, draw order and RGB output."""

import numpy as np
import pytest

from src.figures.rendering import _strokes, draw_frame


BLUE = [39, 125, 168]
ORANGE = [212, 123, 38]


def test_split_colors_widths_and_stable_ties():
    points = np.array([[-2., 0., 0.], [2., 0., 0.]])
    segments, labels, widths, isolated = _strokes(points, np.array([0, 1]), np.array([0]))
    assert not isolated.any()
    np.testing.assert_array_equal(segments[:2], [[[-2, 0], [0, 0]], [[0, 0], [2, 0]]])
    np.testing.assert_array_equal(labels, [0, 1, 0, 1])
    np.testing.assert_array_equal(widths, [.45, .82, .76, 1.58])


def test_half_depths_interleave_with_atoms():
    points = np.array([[0, 0, 0], [4, 0, 4], [2, 0, 2]])
    segments, labels, widths, isolated = _strokes(points, np.array([1, 2, 0]), np.array([0]))
    np.testing.assert_array_equal(isolated, [False, False, True, False, False])
    np.testing.assert_array_equal(labels, [1, 1, 0, 2, 2])
    np.testing.assert_array_equal(widths, [1.58, .82, .76, .82, 1.58])
    np.testing.assert_array_equal(segments[1, 1], segments[3, 0])


def test_default_rgb_canvas_and_equal_scale():
    image = draw_frame([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [1, 2, 0], [0], 2)
    assert image.mode == "RGB" and image.size == (420, 420)
    pixels = np.asarray(image)
    np.testing.assert_array_equal(pixels[210, 150], BLUE)
    np.testing.assert_array_equal(pixels[210, 270], ORANGE)
    np.testing.assert_array_equal(pixels[105, 210], [201, 207, 210])
    assert np.all(pixels[[0, -1], :] == 255) and np.all(pixels[:, [0, -1]] == 255)


@pytest.mark.parametrize("depth,expected", [(-1, BLUE), (0, ORANGE), (1, ORANGE)])
def test_overlapping_atoms_follow_depth_then_input_order(depth, expected):
    image = draw_frame([[0, 0, 0], [0, 0, depth]], [1, 2], [], 1)
    np.testing.assert_array_equal(np.asarray(image)[210, 210], expected)


@pytest.mark.parametrize("depth,expected", [(-1, BLUE), (1, ORANGE)])
def test_crossing_links(depth, expected):
    points = [[-1, 0, 0], [1, 0, 0], [0, -1, depth], [0, 1, depth]]
    image = draw_frame(points, [1, 1, 2, 2], [0, 2], 2)
    np.testing.assert_array_equal(np.asarray(image)[210, 210], expected)


@pytest.mark.parametrize("depth,expected", [(-1, BLUE), (1, ORANGE)])
def test_isolated_atom_and_link_keep_depth_order(depth, expected):
    points = [[-1, 0, 0], [1, 0, 0], [0, 0, depth]]
    image = draw_frame(points, [1, 1, 2], [0], 2)
    np.testing.assert_array_equal(np.asarray(image)[210, 210], expected)


def test_single_atom_custom_panel_and_palette():
    image = draw_frame([[0, 0, 0]], [1], [], 1, palette=("white", "red", "blue"),
                       dpi=200, panel_in=1.5)
    assert image.size == (300, 300)
    np.testing.assert_array_equal(np.asarray(image)[150, 150], [255, 0, 0])


@pytest.mark.parametrize("labels,edges,limit", [
    ([1], [0], 1), ([1], [-1], 1), ([3], [], 1), ([], [], 1), ([1], [], 0),
])
def test_invalid_input(labels, edges, limit):
    with pytest.raises(ValueError):
        draw_frame([[0, 0, 0]], labels, edges, limit)
