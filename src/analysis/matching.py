"""Select NP5 templates, refine camera poses and cache verified matches."""

import json
import logging
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..progress import progress
from .io import MD_FRAME_IDS, LegacyMatchError, read_library, read_starts, read_targets
from .projection import make_bank, make_views, reproject

_BOUNDS = ((-0.5, 0.5),) * 3 + ((-5, 5),) * 2
_POWELL = {"maxfev": 100, "xtol": 0.01, "ftol": 0.001}
_LOG = logging.getLogger(__name__)


class Fit(NamedTuple):
    """A zero-based template index, camera rotation, pixel shift and refined CC."""

    index: int
    rotation: NDArray[np.float64]
    shift_xy_px: NDArray[np.float64]
    cc: float


def shortlist(bank: NDArray, images: NDArray) -> tuple[NDArray, NDArray]:
    """Return the top three distinct templates and their best view per image."""
    if bank.ndim != 3 or len(bank) < 3 or not bank.shape[1] or bank.shape[2] != 4096:
        raise ValueError("Expected at least three templates with 4096-pixel views.")
    if images.ndim != 3 or not len(images) or images.shape[1:] != (64, 64):
        raise ValueError("Expected a non-empty stack of 64 x 64 targets.")
    observed = images.reshape(len(images), -1).T
    score = np.empty((len(images), len(bank)))
    direction = np.empty(score.shape, dtype=int)
    for k, projections in enumerate(bank):
        cc = projections @ observed
        if not np.isfinite(cc).all():
            raise ValueError(f"Non-finite correlation for template {k}.")
        direction[:, k] = cc.argmax(axis=0)
        score[:, k] = cc[direction[:, k], np.arange(len(images))]
    # Preserve Notebook 02's first-view tie break and reversed argsort for models.
    top = np.argsort(score, axis=1)[:, -3:][:, ::-1]
    return top, np.take_along_axis(direction, top, axis=1)


def refine(
    target: NDArray,
    model_ids: NDArray,
    view_ids: NDArray,
    *,
    models: NDArray,
    views: NDArray,
    pixel_a: float,
    **projection_options: float,
) -> list[Fit]:
    """Refine three shortlisted poses by bounded Powell search, highest CC first."""
    if target.shape != (64, 64) or not np.isfinite(target).all():
        raise ValueError("Expected a finite 64 x 64 target.")
    model_ids, view_ids = np.asarray(model_ids), np.asarray(view_ids)
    for ids, count in ((model_ids, len(models)), (view_ids, len(views))):
        if ids.shape != (3,) or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= count)):
            raise ValueError("Expected three valid zero-based template and view indices.")
    if len(np.unique(model_ids)) != 3:
        raise ValueError("Expected three distinct templates.")

    fits = []
    for k, j in zip(model_ids, view_ids):
        def loss(params, j=j, k=k):
            rotation = Rotation.from_rotvec(params[:3]).as_matrix() @ views[j]
            prediction = reproject(models[k], rotation, params[3:], pixel_a, **projection_options)
            return -np.sum(target * prediction)

        result = minimize(
            loss, np.zeros(5), method="Powell",
            bounds=list(_BOUNDS), options=_POWELL.copy(),
        )
        # The notebook uses the best available pose even at the evaluation limit.
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise ValueError(f"Non-finite Powell result for template {k}.")
        rotation = Rotation.from_rotvec(result.x[:3]).as_matrix() @ views[j]
        fits.append(Fit(int(k), rotation, result.x[3:].copy(), float(-result.fun)))
    return sorted(fits, key=lambda fit: fit.cc, reverse=True)


def check_frame_zero(target, models, *, pixel_a=2.7090114, n_views=384, seed=43):
    """Reproduce the NP5 notebook's top-two check even on a match-cache hit."""
    views = make_views(n_views, seed)
    bank = make_bank(models, views, pixel_a)
    ids, angles = shortlist(bank, target[None])
    fits = refine(target, ids[0], angles[0], models=models, views=views, pixel_a=pixel_a)
    found = [MD_FRAME_IDS[fit.index] for fit in fits[:2]]
    scores = [fit.cc for fit in fits[:2]]
    if found != [208, 48] or not np.allclose(scores, [0.50767362, 0.50333733],
                                              rtol=0, atol=0.001):
        raise ValueError(f"Unexpected NP5 frame 0: MD {found}, CC {scores}")
    return fits


def run_matching(
    targets_path: str | Path,
    library_path: str | Path,
    output_path: str | Path,
    *,
    pixel_a: float = 2.7090114,
    n_views: int = 384,
    seed: int = 43,
    reuse: bool = True,
    blur_sigma: float = 1.0,
    sigma_small: float = 1.2,
    sigma_large: float = 8.0,
    window_radius: float = 25.0,
    epsilon: float = 1e-12,
) -> dict[str, NDArray]:
    """Return verified NP5 starting poses, rebuilding stale caches atomically."""
    output = Path(output_path)
    library = Path(library_path)
    if output.suffix.lower() != ".npz" or output.resolve() == Path(targets_path).resolve():
        raise ValueError("Use a separate .npz file for matches.")
    ids, targets = read_targets(targets_path)
    projection = {"blur_sigma": blur_sigma, "sigma_small": sigma_small, "sigma_large": sigma_large,
                      "window_radius": window_radius, "epsilon": epsilon}
    target_hash = sha256(np.ascontiguousarray(targets)).hexdigest()
    library_hash = sha256(library.read_bytes()).hexdigest()
    settings = {
        "protocol": "NP5-match-v1", "frame_ids": ids.tolist(), "targets_sha256": target_hash,
        "library_sha256": library_hash, "pixel_size_A": pixel_a, "projection": projection,
        "n_views": n_views, "seed": seed, "top_k": 3, "bounds": _BOUNDS, "powell": _POWELL,
    }
    signature = sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def verify(path):
        return read_starts(path, ids, targets, library, pixel_a, signature=signature, **projection)

    if output.is_file():
        try:
            cached = verify(output)
        except LegacyMatchError:
            raise
        except (ValueError, KeyError, BadZipFile, EOFError, TypeError) as exc:
            _LOG.warning("Rebuilding invalid cache %s: %s", output, exc)
        else:
            if reuse:
                _LOG.info("Reusing verified matches from %s", output)
                return cached

    models = read_library(library)
    views = make_views(n_views, seed)
    bank = make_bank(models, views, pixel_a, **projection)

    def candidates_by_frame():
        # Preserve separate first-frame and remaining-frame matrix products.
        for batch in (targets[:1], targets[1:]):
            top, directions = shortlist(bank, batch)
            yield from zip(batch, top, directions, strict=True)

    winners = []
    for target, candidates, angles in progress(candidates_by_frame(), "Matching", len(ids)):
        fits = refine(target, candidates, angles, models=models, views=views,
                      pixel_a=pixel_a, **projection)
        winners.append(fits[0])
    indices = np.array([fit.index for fit in winners], dtype=np.int64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "frame_matches.npz"
        np.savez_compressed(
            temporary, frame_ids=ids, candidate_ids=np.asarray(MD_FRAME_IDS)[indices],
            pdb_model_ids=indices + 1, rotations=np.stack([fit.rotation for fit in winners]),
            shifts_xy_px=np.stack([fit.shift_xy_px for fit in winners]),
            cc=np.array([fit.cc for fit in winners]), pixel_size_A=pixel_a,
            targets_sha256=target_hash, library_sha256=library_hash, signature=signature,
        )
        checked = verify(temporary)
        temporary.replace(output)
    _LOG.info("Saved %d verified matches to %s", len(ids), output)
    return checked
