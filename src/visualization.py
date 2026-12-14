"""Preprocessing previews for notebooks and non-interactive exports."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from .analysis.io import MD_FRAME_IDS
from .analysis.matching import Fit
from .analysis.projection import reproject
from .preprocessing import FrameResult


def plot_preprocessing(result: FrameResult, frame_id: int = 0) -> Figure:
    """Return the original image with overlays, crop and fitting input."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    panels = (
        (result.image, f"Frame {frame_id}"),
        (result.crop, "Crop"),
        (result.target, "Inverted & filtered"),
    )
    for ax, (pixels, title) in zip(axes, panels):
        ax.imshow(pixels, cmap="gray")
        ax.set(title=title, xticks=[], yticks=[])

    axes[0].contour(result.mask, levels=[0.5], colors=["deepskyblue"])
    cx, cy = result.center_xy
    height, width = result.crop.shape
    corner = (cx - width / 2, cy - height / 2)
    axes[0].add_patch(Rectangle(corner, width, height, fill=False, color="orange"))
    return fig


def save_preprocessing_preview(
    result: FrameResult, output_path: str | Path, frame_id: int = 0
) -> Path:
    """Save a 300 DPI PNG and close only the figure created for this export."""
    path = Path(output_path)
    if path.suffix.lower() != ".png":
        raise ValueError("Preview output must be a PNG file.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_preprocessing(result, frame_id)
    try:
        fig.savefig(path, format="png", dpi=300)
    finally:
        plt.close(fig)
    return path


def plot_frame_zero(
    target: NDArray, fits: list[Fit], models: NDArray, pixel_a: float, **projection_options: float
) -> Figure:
    """Show the experimental target and all three refined poses on one gray scale."""
    if len(fits) != 3:
        raise ValueError("Expected three refined fits.")
    panels = [target]
    titles = ["Frame 0"]
    for fit in fits:
        panels.append(reproject(
            models[fit.index], fit.rotation, fit.shift_xy_px, pixel_a, **projection_options
        ))
        titles.append(f"MD {MD_FRAME_IDS[fit.index]} · CC {fit.cc:.4f}")
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.3), layout="constrained")
    low, high = np.min(panels), np.max(panels)
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel, cmap="gray", origin="upper", interpolation="nearest", vmin=low, vmax=high)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    return fig


@plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                 "pdf.fonttype": 42, "svg.fonttype": "none"})
def comparison_figure(target, projection, method, fid, cc, gray_limits, diff_limit):
    fig, axes = plt.subplots(1, 3, figsize=(5.4, 1.93))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.025, top=0.88, wspace=0.045)
    panels = [(target, "gray", *gray_limits, f"LP-TEM · frame {fid}"),
              (projection, "gray", *gray_limits, f"{method} PDB · CC {cc:.4f}"),
              (target - projection, "RdBu_r", -diff_limit, diff_limit, "LP-TEM − PDB")]
    for ax, (image, cmap, low, high, title) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, vmin=low, vmax=high, origin="upper", interpolation="nearest")
        ax.set_title(title, fontsize=8, pad=4)
        ax.set_axis_off()
    return fig
