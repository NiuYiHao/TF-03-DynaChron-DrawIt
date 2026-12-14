"""Read NP5 fitting targets and the ordered C-alpha candidate library."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .projection import reproject


# Array index k corresponds to PDB MODEL k + 1 and original MD frame 16 * k.
MD_FRAME_IDS = tuple(range(0, 512, 16))
N_RESIDUES = 414


def read_targets(
    path: str | Path, *, full_np5: bool = True
) -> tuple[NDArray, NDArray[np.float64]]:
    """Return sorted frame IDs and paired normalized images, without rescaling.

    The full run requires frames 0 through 149. For a subset, frame 0 is
    still required as the reference frame.
    """
    with np.load(path, allow_pickle=False) as data:
        if not {"frame_ids", "targets"}.issubset(data.files):
            raise ValueError("Expected frame_ids and targets in the NPZ archive.")
        ids = data["frame_ids"]
        targets = data["targets"]

    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("frame_ids must be a one-dimensional integer array.")
    if len(np.unique(ids)) != len(ids) or 0 not in ids or (ids < 0).any():
        raise ValueError("Expected unique non-negative frame IDs including frame 0.")
    order = np.argsort(ids)
    ids = ids[order]
    if full_np5 and not np.array_equal(ids, np.arange(150)):
        raise ValueError("Full NP5 analysis requires frames 0 through 149.")
    if targets.shape != (len(ids), 64, 64) or targets.dtype.kind not in "fiu":
        raise ValueError("Expected one real 64 x 64 target per frame ID.")
    images = targets.astype(np.float64, copy=False)[order]
    flat = images.reshape(len(ids), -1)
    if not np.isfinite(flat).all():
        raise ValueError("Targets must contain only finite values.")
    if not np.allclose(flat.mean(axis=1), 0, atol=1e-7, rtol=0):
        raise ValueError("Each target must have zero mean.")
    if not np.allclose(np.linalg.norm(flat, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Each target must have unit L2 norm.")
    return ids, images


def read_library(
    path: str | Path, with_residues: bool = False
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Center each MODEL in angstroms and optionally return PDB columns 18–27.

    The fixed-width keys retain residue name, chain, number and insertion code
    in the order used by Notebook 02.
    """
    models = {}
    current = None
    for number, line in enumerate(Path(path).read_text(encoding="ascii").splitlines(), 1):
        record = line[:6].strip()
        if record == "MODEL":
            if current is not None:
                raise ValueError(f"Missing ENDMDL before line {number}.")
            current = int(line[6:].strip())
            if current in models:
                raise ValueError(f"Duplicate MODEL {current}.")
            models[current] = {}
        elif record == "ENDMDL":
            if current is None:
                raise ValueError(f"Unexpected ENDMDL at line {number}.")
            current = None
        elif record == "ATOM" and line[12:16].strip() == "CA":
            if current is None:
                raise ValueError(f"CA outside MODEL at line {number}.")
            try:
                identity = (line[21], int(line[22:26]), line[26])
                xyz = [float(line[i:i + 8]) for i in (30, 38, 46)]
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Invalid CA record at line {number}.") from exc
            if identity in models[current]:
                raise ValueError(f"Duplicate CA in MODEL {current} at line {number}.")
            models[current][identity] = (line[17:27], xyz)

    if current is not None:
        raise ValueError(f"Missing ENDMDL for MODEL {current}.")
    if sorted(models) != list(range(1, len(MD_FRAME_IDS) + 1)):
        raise ValueError("Expected NP5 MODEL numbers 1 through 32.")

    residues = [key for key, _ in models[1].values()]
    coords = np.empty((len(models), N_RESIDUES, 3), dtype=np.float64)
    for serial, atoms in models.items():
        if len(atoms) != N_RESIDUES or [key for key, _ in atoms.values()] != residues:
            raise ValueError(f"MODEL {serial} must contain the same 414 ordered CA residues.")
        coords[serial - 1] = [xyz for _, xyz in atoms.values()]
    if not np.isfinite(coords).all():
        raise ValueError("CA coordinates must be finite.")
    centered = coords - coords.mean(axis=1, keepdims=True)
    return (centered, np.asarray(residues)) if with_residues else centered


class LegacyMatchError(ValueError):
    """An unsigned match archive must be checked separately, never overwritten."""


def read_starts(
    path: str | Path,
    frame_ids: NDArray,
    targets: NDArray,
    library: str | Path,
    pixel_a: float,
    *,
    signature: str | None = None,
    verify_legacy: bool = False,
    **projection_options: float,
) -> dict[str, NDArray]:
    """Verify the input identity, poses and reprojected scores of a match table.

    Normal reads require the expected cache signature. Explicit legacy checks
    only support the original unsigned schema and do not migrate it.
    """
    fields = ("frame_ids", "candidate_ids", "pdb_model_ids", "rotations", "shifts_xy_px", "cc")
    with np.load(path, allow_pickle=False) as data:
        unsigned = "targets_sha256" not in data and "signature" not in data
        if unsigned and not verify_legacy:
            raise LegacyMatchError("Unsigned archive: verify explicitly and use a separate cache path.")
        if verify_legacy != unsigned:
            raise ValueError("Legacy verification requires an unsigned archive.")
        if not unsigned:
            digest = sha256(np.ascontiguousarray(targets)).hexdigest()
            if not signature or data["signature"].item() != signature:
                raise ValueError("Match signature mismatch.")
            if data["targets_sha256"].item() != digest:
                raise ValueError("Target hash mismatch.")
        if data["library_sha256"].item() != sha256(Path(library).read_bytes()).hexdigest():
            raise ValueError("Library hash mismatch.")
        scale = data["pixel_size_A"].item()
        if not np.isclose(scale, pixel_a, atol=1e-10, rtol=0):
            raise ValueError("Pixel size mismatch.")
        result = {key: data[key] for key in fields}

    n = len(frame_ids)
    for key in fields[:3]:
        values = result[key]
        if values.dtype.kind not in "iu" or values.shape != (n,):
            raise ValueError(f"Invalid {key}.")
    if not np.array_equal(result["frame_ids"], frame_ids) or len(np.unique(frame_ids)) != n:
        raise ValueError("Frame IDs or order differ.")
    serial = result["pdb_model_ids"]
    if np.any((serial < 1) | (serial > len(MD_FRAME_IDS))):
        raise ValueError("PDB model ID out of range.")
    if not np.array_equal(result["candidate_ids"], np.asarray(MD_FRAME_IDS)[serial - 1]):
        raise ValueError("MD frame mapping mismatch.")

    rotations, shifts, scores = (result[k] for k in fields[3:])
    for key, shape in zip(fields[3:], ((n, 3, 3), (n, 2), (n,))):
        values = result[key]
        if values.dtype.kind != "f" or values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}.")
    if not (
        np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5, rtol=0)
        and np.allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("Invalid rotation matrices.")
    if np.any(np.abs(shifts) > 5):
        raise ValueError("Pixel shift outside Powell bounds.")
    if targets.shape != (n, 64, 64):
        raise ValueError("Expected one 64 x 64 target per frame.")
    models = read_library(library)
    for i, model in enumerate(serial):
        image = reproject(models[int(model) - 1], rotations[i], shifts[i], pixel_a, **projection_options)
        if not np.isclose(np.sum(targets[i] * image), scores[i], atol=1e-8, rtol=0):
            raise ValueError(f"CC mismatch for frame {frame_ids[i]}.")
    return result
