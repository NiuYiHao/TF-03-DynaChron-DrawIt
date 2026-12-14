"""Inspect preview content and non-interactive PNG output."""

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from PIL import Image

from src.preprocessing import preprocess_frame
from src.visualization import plot_preprocessing, save_preprocessing_preview


@pytest.fixture
def frame():
    image = np.arange(96 * 96).reshape(96, 96)
    mask = np.zeros_like(image)
    mask[40:44, 50:55] = 255
    return preprocess_frame(image, mask)


def test_preview_panels_and_overlays(frame):
    fig = plot_preprocessing(frame, 75)
    try:
        assert isinstance(fig, Figure)
        assert [a.get_title() for a in fig.axes] == ["Frame 75", "Crop", "Inverted & filtered"]
        for ax, pixels in zip(fig.axes, (frame.image, frame.crop, frame.target)):
            np.testing.assert_array_equal(ax.images[0].get_array(), pixels)
            assert ax.images[0].get_cmap().name == "gray"
            assert not len(ax.get_xticks()) and not len(ax.get_yticks())
        left = fig.axes[0]
        box = left.patches[0]
        assert box.get_bbox().bounds == (20, 9.5, 64, 64)
        assert not box.get_fill()
        assert box.get_edgecolor() == to_rgba("orange")
        contour = left.collections[0]
        np.testing.assert_allclose(contour.get_edgecolor()[0], to_rgba("deepskyblue"))
        assert contour.get_paths()[0].get_extents().bounds == (49.5, 39.5, 5, 4)
    finally:
        plt.close(fig)


def test_save_png(frame, tmp_path):
    before = plt.get_fignums()
    path = tmp_path / "outputs/preview.png"
    assert save_preprocessing_preview(frame, path) == path
    assert plt.get_fignums() == before
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == (2700, 900)
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        image.verify()


def test_invalid_preview_extension(frame, tmp_path):
    with pytest.raises(ValueError, match="PNG"):
        save_preprocessing_preview(frame, tmp_path / "preview.jpg")
