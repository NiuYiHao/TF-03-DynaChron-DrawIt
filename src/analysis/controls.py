"""Optional known-pose NP5 control from notebook 02, section 9."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .io import read_library
from .projection import project


def _simulate(ref, pixel_a):
    ids = np.arange(150)
    axis = np.array([0.37, 0.61, 0.70])
    axis /= np.linalg.norm(axis)
    angles = ids[:, None] * np.deg2rad(2.4) * axis
    rotations = Rotation.from_rotvec(angles).as_matrix() @ Rotation.random(random_state=731).as_matrix()
    images = np.stack([project(ref @ r.T, pixel_a) for r in rotations])
    control = {"frame_ids": ids, "pdb_model_ids": np.ones(len(ids), dtype=int),
                   "candidate_ids": np.zeros(len(ids), dtype=int), "rotations": rotations,
                   "shifts_xy_px": np.zeros((len(ids), 2)), "cc": (images * images).sum((1, 2))}
    return images, control


def _motion_errors(coords, ref, chains, numbers):
    """Remove RRM1 rigid motion and measure residual RRM2 motion against truth."""
    rrm1 = (chains == "X") & (numbers >= 104) & (numbers <= 176)
    rrm2 = (chains == "X") & (numbers >= 192) & (numbers <= 262)
    if min(rrm1.sum(), rrm2.sum()) < 3:
        raise ValueError("请核对 RRM1、RRM2 的链号和残基范围")

    def rotation_to(moving, fixed):
        m, f = moving - moving.mean(0), fixed - fixed.mean(0)
        u, _, vt = np.linalg.svd(m.T @ f)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        return u @ vt

    displacements, angles_deg = [], []
    for xyz in coords.astype(np.float64):
        aligned = (xyz - xyz[rrm1].mean(0)) @ rotation_to(xyz[rrm1], ref[rrm1]) + ref[rrm1].mean(0)
        displacements.append(np.linalg.norm(aligned[rrm2].mean(0) - ref[rrm2].mean(0)))
        rotation = rotation_to(aligned[rrm2], ref[rrm2])
        angles_deg.append(np.rad2deg(Rotation.from_matrix(rotation).magnitude()))
    return np.asarray(displacements), np.asarray(angles_deg)


def rigid_control(library, output_dir, *, enabled=False, pixel_a=2.7090114, steps=20,
                  batch_size=32, seed=1, lr=1e-4, device="cpu", reuse=True):
    """Return the motion-error archive, or skip all I/O and training when disabled."""
    if not enabled:
        return None

    from .cryostar.training import _save_npz, _train_groups, _validate_options

    _validate_options(steps, batch_size, seed, lr)
    models, keys = read_library(library, with_residues=True)
    ref = models[0]
    images, starts = _simulate(ref, pixel_a)
    path = _train_groups(
        images, starts, models, keys, output_dir, label="rigid_control",
        library_hash=sha256(Path(library).read_bytes()).hexdigest(),
        signature="rigid-control-v1", pixel_a=pixel_a, steps=steps, batch_size=batch_size,
        seed=seed, lr=lr, device=device, reuse=reuse,
    )
    with np.load(path, allow_pickle=False) as result:
        distances, angles = _motion_errors(
            result["coords_A"], ref, result["chain_ids"], result["residue_ids"]
        )
        run_key = result["run_key"]
    error_path = path.with_name("rigid_motion_error.npz")
    _save_npz(error_path, **starts, reference_A=ref, pixel_size_A=pixel_a, run_key=run_key,
              rrm2_centroid_error_A=distances, rrm2_angle_error_deg=angles)
    return error_path
