"""Compare the experimental camera with the shared display camera."""

import json
import logging
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from ..analysis.projection import project
from ..analysis.trajectory import read_trajectory
from ..preprocessing import load_and_preprocess_frame
from .rendering import read_frame


def diversity(coords, hashes):
    unique = len(np.unique(coords, axis=0))
    counts = np.unique(hashes, return_counts=True)[1]
    rmsd = np.sqrt(np.mean(np.sum(np.diff(coords, axis=0)**2, axis=-1), axis=1))
    return dict(frames=len(coords), unique_pdb_coordinates=unique,
                unique_rgb=len(counts), max_rgb_repetitions=int(counts.max()),
                duplicate_rgb_fraction=1 - len(counts) / len(coords),
                consecutive_rmsd_A=rmsd.tolist())


def validation_report(config, source, frames, picks, destination):
    header, models = read_trajectory(source)
    params = config["figures"]
    dpi = params["dpi"]
    size = int(dpi * params["panel_in"])
    ids = [model[0] for model in models]
    if ids != list(frames.paths):
        raise ValueError("Frame IDs differ between the trajectory and rendered images")
    rows, hashes = [], []
    for fid, _, xyz, rotation, shift, score in models:
        rgb = read_frame(frames.paths[fid], fid, frames.render_id, dpi, size)
        hashes.append(sha256(rgb.tobytes()).hexdigest())
        if fid not in picks:
            continue
        raw = load_and_preprocess_frame(fid, config)
        pred = project(xyz @ rotation.T + shift, float(header["PIXEL_A"]))
        cc = float(np.sum(raw.target * pred))
        if not np.isclose(cc, score, atol=1e-4, rtol=0):
            raise ValueError(f"Frame {fid}: projection CC differs from PDB")
        rows.append((fid, cc, raw.image, raw.target, pred, raw.target - pred, rgb))

    stats = diversity(np.stack([m[2] for m in models]), hashes)
    stats.update(frame_ids=ids, render_id=frames.render_id, projection_cc={r[0]: r[1] for r in rows})
    fig = Figure(figsize=(10, 2 * len(rows) + .55), layout="constrained")
    axes = fig.subplots(len(rows), 5, squeeze=False)
    gray = max(np.abs(a).max() for row in rows for a in row[3:5])
    diff = max(1e-12, max(np.abs(row[5]).max() for row in rows))
    for panels, (fid, cc, *images) in zip(axes, rows):
        for j, (ax, pixels) in enumerate(zip(panels, images)):
            limits = {1: gray, 2: gray, 3: diff}
            ax.imshow(pixels, cmap="RdBu_r" if j == 3 else "gray", interpolation="nearest",
                      **(dict(vmin=-limits[j], vmax=limits[j]) if j in limits else {}))
            ax.set_axis_off()
        panels[0].text(0, .02, f"Frame {fid}", transform=panels[0].transAxes,
                       color="white", backgroundcolor="#26343B")
        panels[2].text(0, .02, f"CC {cc:.4f}", transform=panels[2].transAxes,
                       color="white", backgroundcolor="#26343B")
    for ax, label in zip(axes[0], ("Raw image", "Target", "PDB projection",
                                   "Target - projection", "Shared 3D view")):
        ax.set_title(label, fontsize=11)
    fig.supxlabel(f"Residual range: {-diff:.4f} (blue) to +{diff:.4f} (red)", fontsize=10)
    with TemporaryDirectory(dir=destination) as tmp:
        png = destination / "validation.png"
        report = destination / "diversity.json"
        staged = Path(tmp) / png.name
        fig.savefig(staged, dpi=180, metadata={"FrameIDs": ",".join(map(str, picks)),
                                              "RenderID": frames.render_id})
        with Image.open(staged) as image:
            image.load()
        data = staged.with_name(report.name)
        data.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
        staged.replace(png)
        data.replace(report)
    logging.getLogger("Figures").info("%d frames, %d unique PDB coordinate sets, %d unique RGB images. Saved %s and %s",
                                      len(ids), stats["unique_pdb_coordinates"], stats["unique_rgb"], png, report)
