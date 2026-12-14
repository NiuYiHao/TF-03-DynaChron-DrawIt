"""Connect trajectory selection, frame rendering and horizontal figure assembly."""

import logging
from pathlib import Path

from matplotlib.colors import is_color_like

from ..utils import _required
from .assembly import assemble, choose_frames
from .rendering import render_frames
from .trajectory import find_trajectory, read_trajectory

_LOG = logging.getLogger("Figures")


def run_figures(config: dict, trajectory_path=None) -> Path:
    """Render the current analysis result or an explicitly selected standalone input."""
    params = _required(config, "figures", dict)
    unknown = set(params) - {"trajectory_pdb", "rrm1", "rrm2", "palette", "dpi",
                             "panel_in", "n_show", "show_ids"}
    if unknown:
        raise ValueError(f"Unknown figures options: {unknown}")
    output = Path(config["paths"]["outputs"])
    specified = params.get("trajectory_pdb")
    if trajectory_path is None and specified is not None and not isinstance(specified, (str, Path)):
        raise ValueError("figures.trajectory_pdb must be a path or null")
    source = find_trajectory(output / "analysis" / "trajectories", specified,
                             trajectory_path=trajectory_path)
    options = {key: _required(config, f"figures.{key}", kind) for key, kind in
               (("rrm1", list), ("rrm2", list), ("palette", list), ("dpi", int), ("panel_in", float))}
    if any(len(options[k]) != 3 for k in ("rrm1", "rrm2", "palette")):
        raise ValueError("Expected two [chain, start, end] regions and three colors")
    if not all(isinstance(c, str) and is_color_like(c) for c in options["palette"]):
        raise ValueError("Invalid figures.palette colors")
    ids, _, _ = read_trajectory(source)
    picks = choose_frames(ids, params.get("n_show", 5), params.get("show_ids"))
    _LOG.info("Trajectory: %s", source)
    _LOG.info("Frames: %d; selected: %s", len(ids), picks.tolist())
    frames = render_frames(source, output / "frames", **options)
    plate = assemble(picks, frames, source, output / "figures" / "trajectory.png", **options)
    if trajectory_path is not None and "preprocessing" in config and "analysis" in config:
        from .validation import validation_report

        validation_report(config, source, frames, picks, plate.parent)
    _LOG.info("Frames saved: %s (RenderID %s)", output / "frames", frames.render_id)
    _LOG.info("Saved: %s", plate)
    _LOG.info("Completed successfully.")
    return plate
