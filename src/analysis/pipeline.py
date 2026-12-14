"""Run NP5 matching, optional training and audited trajectory export."""

import logging
from pathlib import Path

import numpy as np

from ..utils import PROJECT_ROOT, _required
from .trajectory import export_trajectories

_LOG = logging.getLogger("Analysis")


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Expected a non-empty analysis path")
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def _options(config, section, fields):
    opts = _required(config, f"analysis.{section}", dict)
    if set(opts) != set(fields):
        raise ValueError(f"analysis.{section} requires {sorted(fields)}")
    for name, kind in fields.items():
        value = _required(config, f"analysis.{section}.{name}", kind)
        if name == "seed" and not 0 <= value < 2**32:
            raise ValueError(f"Invalid {section} seed")
        if name in ("n_views", "lr", "steps", "batch_size") and value <= 0:
            raise ValueError(f"{section}.{name} must be positive")
    return dict(opts)


def _train(config, targets, output):
    import torch

    from .controls import rigid_control
    from .cryostar.training import run_star
    from .matching import run_matching

    params = config["analysis"]
    library = _path(params.get("library"))
    scale = float(_required(config, "analysis.pixel_a", float))
    if scale <= 0:
        raise ValueError("analysis.pixel_a must be positive")
    matching = _options(config, "matching", {"n_views": int, "seed": int, "reuse": bool})
    training = _options(config, "training", {"steps": int, "batch_size": int, "seed": int,
                                                  "lr": float, "reuse": bool})
    control = params.get("rigid_control", False)
    if type(control) is not bool:
        raise ValueError("analysis.rigid_control must be boolean")
    device = params.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unsupported or unavailable analysis device: {device}")
    _LOG.info("Device: %s; matching %d views; training %d steps per MODEL",
              device, matching["n_views"], training["steps"])
    matches = output / "frame_matches.npz"
    starts = run_matching(targets, library, matches, pixel_a=scale, **matching)
    _LOG.info("Matched %d frames, %d MODEL groups, median CC %.6f", len(starts["cc"]),
              len(np.unique(starts["pdb_model_ids"])), np.median(starts["cc"]))
    with np.load(matches, allow_pickle=False) as saved:
        signature = saved["signature"].item()
    refined = run_star(targets, matches, library, output, signature=signature,
                       pixel_a=scale, device=device, **training)
    _LOG.info("Refined: %s", refined)
    if control:
        errors = rigid_control(library, output, enabled=True, pixel_a=scale, device=device, **training)
        _LOG.info("Rigid control: %s", errors)
    return refined


def run_analysis(config, targets_path=None):
    """Return the verified PDB paths by method, without searching for the newest run."""
    params = _required(config, "analysis", dict)
    unknown = set(params) - {"mode", "device", "targets", "library", "output_dir", "pixel_a",
                             "matching", "training", "rigid_control", "export"}
    if unknown:
        raise ValueError(f"Unknown analysis options: {unknown}")
    mode = params.get("mode", "full")
    if mode not in ("full", "export_only"):
        raise ValueError("analysis.mode must be full or export_only")
    targets = _path(params.get("targets") if targets_path is None else targets_path)
    output = _path(params.get("output_dir"))
    choices = dict(_required(config, "analysis.export", dict))
    if set(choices) - {"CryoSTAR", "CryoDyna"} or choices.get("CryoDyna") == "auto":
        raise ValueError("Use CryoSTAR or CryoDyna. CryoDyna requires an explicit NPZ path.")
    if mode == "full" and choices.get("CryoSTAR", "auto") != "auto":
        raise ValueError("Use export_only to select an existing CryoSTAR input")
    for method, value in choices.items():
        if value is not None and value != "auto":
            choices[method] = _path(value)
            if not choices[method].is_file():
                raise FileNotFoundError(choices[method])
    _LOG.info("Mode: %s; targets: %s", mode, targets)
    if mode == "full":
        choices["CryoSTAR"] = _train(config, targets, output)
    else:
        _LOG.info("Device: CPU (NumPy); skipping matching, training and control")
    paths = export_trajectories(choices, output, target_path=targets,
                                data_dir=config["paths"]["raw_data"])
    for method, pdb in paths.items():
        audit = pdb.with_name("projection_check.npz")
        with np.load(audit, allow_pickle=False) as data:
            _LOG.info("%s: %d frames, median PDB CC %.6f, max absolute CC error %.6g",
                      method, len(data["frame_ids"]), np.median(data["cc_from_pdb"]),
                      np.max(np.abs(data["delta_cc"])))
        _LOG.info("PDB: %s", pdb)
        _LOG.info("Audit: %s", audit)
    _LOG.info("Completed successfully.")
    return paths
