"""Experimental image preprocessing for DynaChron."""

import itertools
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import map_coordinates

from .progress import progress
from .filters import apply_dog_filter, make_super_gaussian_window, normalize_target

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FrameResult:
    """One experimental frame and its derived arrays, with center in (x, y) order."""

    image: NDArray[np.float64]
    mask: NDArray[np.bool_]
    center_xy: tuple[float, float]
    crop: NDArray[np.float64]
    target: NDArray[np.float64]


def load_grayscale(path: str | Path) -> NDArray[np.float64]:
    """Read an image as a 2D float64 array of Pillow L intensities (0–255)."""
    with Image.open(path) as image:
        return np.array(image.convert("L"), dtype=np.float64)


def binarize_mask(
    grayscale: NDArray, image_shape: tuple[int, int], threshold: float = 127
) -> NDArray[np.bool_]:
    """Select pixels strictly above threshold in a matching 2D grayscale mask.

    Raise ValueError if the mask lacks either foreground or background.
    """
    if grayscale.ndim != 2 or grayscale.shape != image_shape:
        raise ValueError(
            f"Expected a 2D mask matching image shape {image_shape}, got {grayscale.shape}."
        )
    mask = grayscale > threshold
    if not mask.any():
        raise ValueError("Mask has no foreground pixels.")
    if mask.all():
        raise ValueError("Mask has no background pixels.")
    return mask


def compute_centroid(mask: NDArray[np.bool_]) -> tuple[float, float]:
    """Return the mean foreground pixel coordinates as zero-based (x, y)."""
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Expected a 2D boolean mask.")
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        raise ValueError("Mask has no foreground pixels.")
    cy, cx = coordinates.mean(axis=0)
    return float(cx), float(cy)


def crop_centered(
    image: NDArray,
    center_xy: tuple[float, float],
    size: int = 64,
    *,
    interpolation_order: int = 1,
    boundary_mode: str = "reflect",
) -> NDArray[np.float64]:
    """Sample a square crop around (x, y) without rounding the center.

    For even sizes the center falls between the four middle pixels.
    By default, use bilinear interpolation and reflect at image boundaries.
    """
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a non-empty 2D image.")
    if not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("Crop size must be a positive integer.")
    cx, cy = center_xy
    if not np.isfinite([cx, cy]).all():
        raise ValueError("Crop center coordinates must be finite.")

    y, x = np.mgrid[:size, :size]
    offset = (size - 1) / 2
    return map_coordinates(
        np.asarray(image, dtype=np.float64),
        [y + cy - offset, x + cx - offset],
        order=interpolation_order,
        mode=boundary_mode,
    )


def prepare_target(
    crop: NDArray,
    *,
    sigma_small: float = 1.2,
    sigma_large: float = 8.0,
    window_radius: float = 25.0,
    epsilon: float = 1e-12,
) -> NDArray[np.float64]:
    """Convert a square experimental crop to a normalized fitting target."""
    if crop.ndim != 2 or crop.shape[0] != crop.shape[1] or not crop.size:
        raise ValueError("Expected a non-empty square 2D crop.")
    window = make_super_gaussian_window(crop.shape[0], window_radius)
    # Invert experimental intensities in floating point to avoid unsigned wraparound.
    inverted = -np.asarray(crop, dtype=np.float64)
    filtered = apply_dog_filter(inverted, sigma_small, sigma_large, window)
    return normalize_target(filtered, epsilon)


def preprocess_frame(
    image: NDArray, mask: NDArray, config: dict | None = None
) -> FrameResult:
    """Process grayscale arrays using the project config's preprocessing section."""
    settings = (config or {}).get("preprocessing", {})
    pixels = np.asarray(image, dtype=np.float64)
    foreground = binarize_mask(mask, pixels.shape, settings.get("mask_threshold", 127))
    center = compute_centroid(foreground)
    crop = crop_centered(
        pixels,
        center,
        size=settings.get("crop_size", 64),
        interpolation_order=settings.get("interpolation_order", 1),
        boundary_mode=settings.get("boundary_mode", "reflect"),
    )
    target = prepare_target(
        crop,
        **settings.get("filter", {}),
        **settings.get("normalization", {}),
    )
    return FrameResult(
        image=pixels, mask=foreground, center_xy=center, crop=crop, target=target
    )


def _input_dirs(config: dict) -> tuple[Path, Path]:
    root = PROJECT_ROOT / config["paths"]["raw_data"]
    dataset = config["dataset"]
    return root / dataset["image_dir"], root / dataset["mask_dir"]


def load_and_preprocess_frame(frame: int, config: dict) -> FrameResult:
    """Load a configured image/mask pair and process it without writing files."""
    dataset = config["dataset"]
    images, masks = _input_dirs(config)
    image_path = images / dataset["image_pattern"].format(frame=frame)
    mask_path = masks / dataset["mask_pattern"].format(frame=frame)
    try:
        return preprocess_frame(load_grayscale(image_path), load_grayscale(mask_path), config)
    except ValueError as exc:
        raise ValueError(f"Frame {frame}: {exc}") from exc


def _save_verified_npz(output: Path, arrays: dict[str, NDArray]) -> None:
    """Publish only after every compressed array round-trips without changes."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(temporary, **arrays)
        with np.load(temporary, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays):
                raise ValueError("Unexpected fields in temporary NPZ.")
            for key, expected in arrays.items():
                actual = saved[key]
                if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                    raise ValueError(f"NPZ verification failed for {key}.")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def export_frames(frames: Iterable[int], config: dict, output_path: str | Path) -> Path:
    """Export an increasing sequence of frame IDs compatible with Notebook 02."""
    output = PROJECT_ROOT / output_path
    if output.suffix.lower() != ".npz":
        raise ValueError("Output must be an .npz file.")
    ids = list(frames)
    if not ids or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in ids
    ):
        raise ValueError("Expected a non-empty sequence of integer frame IDs.")
    ids = [int(i) for i in ids]
    if ids[0] != 0 or any(a >= b for a, b in itertools.pairwise(ids)):
        raise ValueError("Frame IDs must start at 0 and be strictly increasing.")
    if config.get("preprocessing", {}).get("crop_size", 64) != 64:
        raise ValueError("Notebook 02 requires 64 x 64 crops.")

    dataset = config["dataset"]
    images, masks = _input_dirs(config)
    centers = np.empty((len(ids), 2), dtype=np.float64)
    raw = np.empty((len(ids), 64, 64), dtype=np.float64)
    targets = np.empty_like(raw)
    for index, frame in enumerate(progress(ids, "Preprocessing")):
        result = load_and_preprocess_frame(frame, config)
        centers[index] = result.center_xy
        raw[index] = result.crop
        targets[index] = result.target

    flat = targets.reshape(len(ids), -1)
    if not (
        np.isfinite(raw).all() and np.isfinite(centers).all()
        and np.allclose(flat.mean(axis=1), 0, atol=1e-7, rtol=0)
        and np.allclose(np.linalg.norm(flat, axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Non-finite data or improperly normalized targets.")

    arrays = {
        "frame_ids": np.asarray(ids, dtype=np.int64),
        "centers_xy": centers,
        "raw": raw,
        "targets": targets,
    }
    for kind, folder in (("image", images), ("mask", masks)):
        pattern = dataset[f"{kind}_pattern"]
        arrays[f"{kind}_dir"] = np.asarray(Path(os.path.relpath(folder, PROJECT_ROOT)).as_posix())
        arrays[f"{kind}_names"] = np.asarray([pattern.format(frame=i) for i in ids])
    _save_verified_npz(output, arrays)
    return output


def run_preprocessing(config: dict) -> Path:
    """Export the configured half-open frame range to processed_data/<name>.npz."""
    dataset = config["dataset"]
    frames = dataset["frames"]
    ids = range(frames["start"], frames["stop"], frames.get("step", 1))
    output = PROJECT_ROOT / config["paths"]["processed_data"] / f"{dataset['name']}.npz"
    return export_frames(ids, config, output)
