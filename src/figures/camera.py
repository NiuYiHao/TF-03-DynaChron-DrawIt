"""One orthographic camera and one display scale for an aligned trajectory."""

import numpy as np
from numpy.typing import NDArray


def _camera_basis(first, rrm1, rrm2):
    """Return the first-frame origin and right-handed axes as columns."""
    origin = first[rrm1].mean(axis=0)
    right = first[rrm2].mean(axis=0) - origin
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)

    reference = first[rrm1] - origin
    perpendicular = reference - np.outer(reference @ right, right)
    if np.linalg.norm(perpendicular) > 1e-8:
        up = np.linalg.svd(perpendicular, full_matrices=False)[2][0]
    else:
        up = np.eye(3)[np.argmin(abs(right))]
    up -= (up @ right) * right
    up /= np.linalg.norm(up)
    # Resolve the sign ambiguity of the first singular vector.
    if up[np.argmax(abs(up))] < 0:
        up *= -1
    return origin, np.column_stack((right, up, np.cross(right, up)))


def common_view(xyz, rrm1, rrm2) -> tuple[NDArray[np.float64], float]:
    """Project sorted frames to (x, y, depth) and return the shared x/y half-range."""
    xyz = np.asarray(xyz, dtype=np.float64)
    rrm1, rrm2 = np.asarray(rrm1), np.asarray(rrm2)
    if xyz.ndim != 3 or not xyz.size or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite nonempty coordinates of shape (frames, residues, 3)")
    for mask in (rrm1, rrm2):
        if mask.dtype != np.bool_ or mask.shape != (xyz.shape[1],) or not mask.any():
            raise ValueError("Expected nonempty boolean masks matching the residue axis")
    if (rrm1 & rrm2).any():
        raise ValueError("RRM1 and RRM2 must not overlap")

    origin, basis = _camera_basis(xyz[0], rrm1, rrm2)
    projected = (xyz - origin) @ basis
    # Depth only determines drawing order. It must not shrink the visible trajectory.
    limit = max(1., 1.06 * np.abs(projected[:, :, :2]).max())
    if not np.isfinite(projected).all() or not np.isfinite(limit):
        raise ValueError("Non-finite camera projection or display range")
    return projected, float(limit)
