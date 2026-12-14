"""Select representative frame IDs and publish a verified trajectory figure."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image

from .domains import backbone_edges
from .rendering import (
    PALETTE,
    RenderedFrames,
    frame_signature,
    png_metadata,
    read_frame,
)
from .trajectory import read_trajectory


def _sorted_ids(values, field):
    # Inspect individual values before NumPy can promote mixed booleans to integers.
    items = np.asarray(values, dtype=object)
    if items.ndim != 1 or not items.size or any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in items
    ):
        raise ValueError(f"{field} must be a nonempty one-dimensional sequence of integers")
    ordered = np.sort(np.asarray(values))
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError(f"{field} must contain distinct frame IDs")
    return ordered


def choose_frames(ids, count=5, requested=None):
    """Select by position in the sorted trajectory, or by explicit original IDs."""
    frames = _sorted_ids(ids, "ids")
    if requested is not None:
        picks = _sorted_ids(requested, "requested")
        missing = picks[~np.isin(picks, frames)]
        if missing.size:
            raise ValueError(f"Frame IDs absent from trajectory: {missing.tolist()}")
        return picks

    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    positions = np.linspace(0, len(frames) - 1, min(int(count), len(frames)))
    # The notebook rounds exact halves up, including position 74.5 in NP5.
    return frames[np.floor(positions + 0.5).astype(np.intp)]


def _plate(picks, frames, palette, dpi, panel_in):
    gap, margin = 0.035, 0.04
    width = len(picks) * panel_in + (len(picks) - 1) * gap + 2 * margin
    height = panel_in + 0.48
    fig = Figure(figsize=(width, height), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(picks), squeeze=False)[0]
    fig.subplots_adjust(left=margin / width, right=1 - margin / width, bottom=0.23 / height,
                        top=1 - 0.25 / height, wspace=gap / panel_in)
    # One viewport for every panel preserves relative size and displacement.
    panels = [read_frame(frames.paths[fid], fid, frames.render_id, dpi, int(dpi * panel_in))
              for fid in picks]
    ink = np.any(np.stack(panels) < 250, axis=(0, 3))
    y, x = np.where(ink)
    for ax, fid, pixels in zip(axes, picks, panels):
        ax.imshow(pixels, interpolation="nearest")
        if x.size:
            half = max(1, 0.55 * max(np.ptp(x), np.ptp(y)))
            cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy + half, cy - half)
        ax.set_axis_off()
        ax.text(0.5, -0.018, f"Frame {fid}", transform=ax.transAxes, ha="center", va="top",
                fontsize=8, fontfamily="DejaVu Sans", color="#26343B")
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, markersize=4.8,
                      markeredgewidth=0, label=label)
               for color, label in zip(palette, ("Other", "RRM1", "RRM2"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               prop={"family": "DejaVu Sans", "size": min(7.5, width * 3.8)},
               handlelength=0.8, handletextpad=0.25, columnspacing=1.4, borderaxespad=0.25)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3].copy())


def assemble(picks, frames: RenderedFrames, trajectory_path, output_path, *,
             rrm1=("X", 104, 176), rrm2=("X", 192, 262), palette=PALETTE,
             dpi=300, panel_in=1.40) -> Path:
    """Assemble only selected entries from the current render and verify before replacement."""
    source, output = Path(trajectory_path), Path(output_path)
    if output.suffix.lower() != ".png" or output.resolve() in {
        source.resolve(), *(path.resolve() for path in frames.paths.values())
    }:
        raise ValueError("Use a separate PNG file for the trajectory figure")
    selected = choose_frames(list(frames.paths), requested=picks)
    pdb_bytes = source.read_bytes()
    ids, _, keys = read_trajectory(source)
    expected = frame_signature(pdb_bytes, keys, backbone_edges(keys), rrm1, rrm2, palette, dpi, panel_in)
    if frames.render_id != expected or not np.isin(selected, ids).all():
        raise ValueError("RenderID or selected frames do not match the trajectory and settings")
    metadata = {"RenderID": expected, "FrameIDs": ",".join(map(str, selected)), "Source": source.name}
    plate = _plate(selected, frames, palette, dpi, panel_in)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        plate.save(staged, dpi=(dpi, dpi), pnginfo=png_metadata(
            expected, FrameIDs=metadata["FrameIDs"], Source=source.name))
        with Image.open(staged) as saved:
            saved.load()
            if (saved.format != "PNG" or saved.mode != "RGB" or saved.size != plate.size
                    or not np.array_equal(saved, plate)
                    or not np.allclose(saved.info.get("dpi", (0, 0)), dpi, rtol=0, atol=0.01271)
                    or any(saved.info.get(k) != v for k, v in metadata.items())):
                raise ValueError("Trajectory PNG failed round-trip verification")
        if source.read_bytes() != pdb_bytes:
            raise ValueError("Trajectory changed during assembly")
        staged.replace(output)
    return output
