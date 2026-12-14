"""Preprocessing previews for notebooks and non-interactive exports."""

from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .preprocessing import FrameResult


def plot_preprocessing(result: FrameResult, frame_id: int = 0) -> Figure:
    """Return the original image with overlays, crop and fitting input."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    panels = (
        (result.image, f"Frame {frame_id}"),
        (result.crop, "Crop"),
        (result.target, "Fit input"),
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
