"""Render and verify trajectory frames on an off-screen Agg canvas."""

import itertools
import re
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import NamedTuple
from uuid import uuid4

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PIL import Image, PngImagePlugin

from ..progress import progress
from .camera import common_view
from .domains import backbone_edges, identify_domains
from .trajectory import read_trajectory

PALETTE = ("#C9CFD2", "#277DA8", "#D47B26")


class RenderedFrames(NamedTuple):
    """Only these original frame IDs belong to this render."""

    render_id: str
    paths: dict[int, Path]


def png_metadata(render_id, **fields):
    info = PngImagePlugin.PngInfo()
    for key, value in {"RenderID": render_id, **fields}.items():
        info.add_text(key, str(value))
    return info


def _strokes(points, domains, edges):
    """Split links at their midpoints and depth-sort both halves with the atoms."""
    left, right = points[edges], points[edges + 1]
    mid = (left + right) / 2
    # A tiny horizontal stroke with round caps reproduces the notebook's CA dots.
    start = np.vstack([left, mid, points])
    end = np.vstack([mid, right, points + [0.0001, 0., 0.]])
    halves = np.r_[domains[edges], domains[edges + 1]]
    labels = np.r_[halves, domains]
    widths = np.r_[np.where(halves > 0, 0.82, 0.45), np.where(domains > 0, 1.58, 0.76)]
    order = np.argsort((start[:, 2] + end[:, 2]) / 2, kind="stable")
    segments = np.stack([start[:, :2], end[:, :2]], axis=1)
    isolated = np.ones(len(points), dtype=bool)
    isolated[edges] = isolated[edges + 1] = False
    unsnapped = np.r_[np.zeros(len(halves), dtype=bool), isolated]
    return segments[order], labels[order], widths[order], unsnapped[order]


def draw_frame(points, domains, edges, limit, *, palette=PALETTE, dpi=300,
               panel_in=1.40) -> Image.Image:
    """Draw one (x, y, depth) array using the trajectory's shared half-range."""
    points = np.asarray(points, dtype=np.float64)
    domains = np.asarray(domains)
    edges = np.asarray(edges)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError("Expected nonempty finite points of shape (N, 3)")
    if (domains.shape != (len(points),) or domains.dtype.kind not in "iu"
            or not np.isin(domains, [0, 1, 2]).all() or len(palette) != 3):
        raise ValueError("Expected one domain label per point and three palette colors")
    if edges.ndim != 1 or (edges.size and (edges.dtype.kind not in "iu"
                                          or np.any(edges < 0) or np.any(edges >= len(points) - 1))):
        raise ValueError("Expected valid backbone edge start indices")
    if not all(np.isfinite(v) and v > 0 for v in (limit, dpi, panel_in)) or dpi * panel_in < 1:
        raise ValueError("Expected a positive display range and a nonempty canvas")

    segments, labels, widths, unsnapped = _strokes(points, domains, edges.astype(np.intp, copy=False))
    fig = Figure(figsize=(panel_in, panel_in), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    # Agg can snap a tiny isolated stroke to zero length. Keep the original
    # snapping for connected chains and split only contiguous runs in depth order.
    colors = np.asarray(palette)[labels]
    boundaries = np.r_[0, np.flatnonzero(np.diff(unsnapped)) + 1, len(segments)]
    for start, stop in itertools.pairwise(boundaries):
        ax.add_collection(LineCollection(
            segments[start:stop], colors=colors[start:stop], linewidths=widths[start:stop],
            capstyle="round", snap=False if unsnapped[start] else None,
        ))
    ax.set_axis_off()
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3].copy())


def read_frame(path, fid, render_id, dpi, side):
    """Decode one RGB frame and validate the same pixels that will be displayed."""
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG" or image.mode != "RGB" or image.size != (side, side):
            raise ValueError(f"Unexpected frame format or dimensions: {path}")
        if image.info.get("FrameID") != str(fid) or image.info.get("RenderID") != render_id:
            raise ValueError(f"Frame metadata mismatch: {path}")
        # PNG stores pixels per metre as integers.
        if not np.allclose(image.info.get("dpi", (0, 0)), dpi, rtol=0, atol=0.01271):
            raise ValueError(f"Frame DPI mismatch: {path}")
        return np.asarray(image)


def _publish(stage, folder):
    """Swap complete directories. Keep the backup outside staging until committed."""
    if not folder.exists():
        stage.rename(folder)
        return
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected a frame directory: {folder}")
    # Never recursively remove unrelated data from an existing destination.
    previous = list(folder.iterdir())
    for item in previous:
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"Unexpected entry in frame directory: {item}")
        if not re.fullmatch(r"frame_-?[0-9]+\.png", item.name):
            if (stage / item.name).exists():
                raise ValueError(f"Conflicting frame filename: {item}")
            copy2(item, stage / item.name)
    backup = folder.with_name(f".{folder.name}-previous-{uuid4().hex}")
    try:
        folder.rename(backup)
        stage.rename(folder)
    except BaseException:
        if backup.exists() and not folder.exists():
            backup.rename(folder)
        raise
    for item in previous:
        (backup / item.name).unlink()
    backup.rmdir()


def frame_signature(pdb_bytes, keys, edges, rrm1, rrm2, palette, dpi, panel_in):
    """Bind the frames to the input bytes and the actual renderer settings."""
    connected = np.zeros(len(keys), dtype=bool)
    connected[edges] = connected[edges + 1] = True
    version = "orthographic-v1" if connected.all() else "orthographic-v2-isolated"
    settings = (tuple(rrm1), tuple(rrm2), list(palette), dpi, float(panel_in), version)
    signature = sha256(pdb_bytes)
    signature.update(repr(settings).encode())
    return signature.hexdigest()


def render_frames(trajectory_path, frames_dir, *, rrm1=("X", 104, 176), rrm2=("X", 192, 262),
                  palette=PALETTE, dpi=300, panel_in=1.40) -> RenderedFrames:
    """Publish a verified PNG set and return its ID and ordered frame-to-path mapping."""
    source, folder = Path(trajectory_path), Path(frames_dir)
    rrm1, rrm2, palette = tuple(rrm1), tuple(rrm2), list(palette)
    if type(dpi) is not int or dpi <= 0:
        raise ValueError("DPI must be a positive integer")
    panel_in = float(panel_in)
    pdb_bytes = source.read_bytes()
    ids, xyz, keys = read_trajectory(source)
    first, second, labels = identify_domains(keys, rrm1, rrm2)
    edges = backbone_edges(keys)
    points, limit = common_view(xyz, first, second)
    render_id = frame_signature(pdb_bytes, keys, edges, rrm1, rrm2, palette, dpi, panel_in)
    paths = {int(fid): folder / f"frame_{fid}.png" for fid in ids}
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "frames"
        stage.mkdir()
        for (fid, path), frame in progress(
                zip(paths.items(), points, strict=True), "Rendering", len(paths)):
            with draw_frame(frame, labels, edges, limit, palette=palette, dpi=dpi,
                            panel_in=panel_in) as image:
                image.save(stage / path.name, dpi=(dpi, dpi),
                           pnginfo=png_metadata(render_id, FrameID=fid))
        for fid, path in paths.items():
            read_frame(stage / path.name, fid, render_id, dpi, int(dpi * panel_in))
        if source.read_bytes() != pdb_bytes:
            raise ValueError(f"Trajectory changed during rendering: {source}")
        _publish(stage, folder)
    return RenderedFrames(render_id, paths)
