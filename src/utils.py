"""General utility functions for DynaChron."""

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml
from PIL import Image

if TYPE_CHECKING:
    import torch

DEFAULT_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _required(config: dict, key: str, kind: type):
    """Read a dotted YAML key and report its full name on errors."""
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"Missing configuration key: {key}")
        value = value[part]
    if kind is float:
        valid = type(value) in (int, float) and np.isfinite(value)
    else:
        valid = type(value) is kind and (kind is not str or value.strip())
    if not valid:
        raise ValueError(f"Invalid {key}: expected {kind.__name__}")
    return value


def _check_inputs(dataset: dict, frames: range) -> None:
    """Check the configured image/mask pairs before starting any output."""
    seen = set()
    for frame in frames:
        sizes = []
        for kind in ("image", "mask"):
            pattern = dataset[f"{kind}_pattern"]
            try:
                name = pattern.format(frame=frame)
            except (KeyError, IndexError, ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid dataset.{kind}_pattern: {pattern}") from exc
            path = dataset[f"{kind}_dir"] / name
            if path in seen:
                raise ValueError(f"Frame {frame}: repeated input path {path}")
            seen.add(path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Frame {frame}: missing {kind} file {path}. "
                    f"Check paths.raw_data, dataset.{kind}_dir and dataset.{kind}_pattern."
                )
            try:
                with Image.open(path) as image:
                    image.load()
                    sizes.append(image.size)
            except (OSError, SyntaxError) as exc:
                raise ValueError(f"Frame {frame}: unreadable {kind} file {path}") from exc
        if sizes[0] != sizes[1]:
            raise ValueError(f"Frame {frame}: image and mask sizes differ: {sizes}")


def _validate_preprocessing(config: dict) -> None:
    """Validate the settings required by the NP5 preprocessing pipeline."""
    name = _required(config, "dataset.name", str)
    if Path(name).name != name or name == "..":
        raise ValueError("dataset.name must be a file stem")
    dataset = config["dataset"]
    for kind in ("image", "mask"):
        folder = _required(config, f"dataset.{kind}_dir", str)
        dataset[f"{kind}_dir"] = config["paths"]["raw_data"] / folder
        _required(config, f"dataset.{kind}_pattern", str)
    start, stop, step = (
        _required(config, f"dataset.frames.{key}", int) for key in ("start", "stop", "step")
    )
    if start != 0 or stop <= 0 or step <= 0:
        raise ValueError("dataset.frames must start at 0 with positive stop and step")
    frames = range(start, stop, step)

    if _required(config, "preprocessing.crop_size", int) != 64:
        raise ValueError("preprocessing.crop_size must be 64 for Notebook 02")
    if not 0 <= _required(config, "preprocessing.mask_threshold", float) < 255:
        raise ValueError("mask_threshold must be in [0, 255)")
    if _required(config, "preprocessing.interpolation_order", int) not in range(6):
        raise ValueError("interpolation_order must be between 0 and 5")
    if _required(config, "preprocessing.boundary_mode", str) not in {
        "reflect", "nearest", "mirror", "constant", "wrap",
        "grid-mirror", "grid-constant", "grid-wrap",
    }:
        raise ValueError("Unsupported boundary_mode")
    small, large, radius = (
        _required(config, f"preprocessing.filter.{key}", float)
        for key in ("sigma_small", "sigma_large", "window_radius")
    )
    if not 0 < small < large or radius <= 0:
        raise ValueError("Expected 0 < sigma_small < sigma_large and window_radius > 0")
    if _required(config, "preprocessing.normalization.epsilon", float) < 0:
        raise ValueError("epsilon must be non-negative")
    if _required(config, "preprocessing.preview.enabled", bool):
        if _required(config, "preprocessing.preview.frame", int) not in frames:
            raise ValueError("preview.frame must be one of the configured frames")
        filename = _required(config, "preprocessing.preview.filename", str)
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".png":
            raise ValueError("preview.filename must be a PNG filename")
    _check_inputs(dataset, frames)


def load_config(path: str | Path) -> dict:
    """Load project-relative YAML and resolve paths independently of the working directory."""
    with (PROJECT_ROOT / path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    _required(config, "project.name", str)
    seed = _required(config, "experiment.seed", int)
    if not 0 <= seed < 2**32:
        raise ValueError("experiment.seed must be in [0, 2**32)")
    _required(config, "experiment.deterministic", bool)
    for key in ("raw_data", "processed_data", "outputs", "checkpoints"):
        folder = _required(config, f"paths.{key}", str)
        config["paths"][key] = (PROJECT_ROOT / folder).resolve()
    if "preprocessing" in config or "dataset" in config:
        _validate_preprocessing(config)
    return config


def set_seed(
    seed: int = DEFAULT_SEED,
    deterministic: bool = True,
) -> None:
    """
    Set random seeds for reproducible experiments.

    Parameters
    ----------
    seed : int
        Global random seed.
    deterministic : bool
        Whether to enforce deterministic PyTorch operations.
    """

    import torch

    # CUDA deterministic configuration
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)

    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic operations
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id: int) -> None:
    """Initialize random seeds for DataLoader workers."""

    import torch

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int = DEFAULT_SEED) -> "torch.Generator":
    """Create a reproducible PyTorch random generator."""

    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator
