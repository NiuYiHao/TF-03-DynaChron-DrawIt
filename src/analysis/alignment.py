"""Rigid alignment on matching chain X RRM1 residue keys."""

import numpy as np


def initial_rrm1(track):
    # 键含链、残基号、插入码、残基名，支持两份输入使用不同的原子排列顺序。
    return {key: p for key, p in zip(track.residues, track.reference)
            if key[0] == "X" and 104 <= key[1] <= 176}


def align_to_reference(xyz, indices, reference):
    """Return aligned whole-model coordinates and row-vector transform Q, b."""
    moving = xyz[indices]
    if len(moving) < 3 or moving.shape != reference.shape:
        raise ValueError("Expected at least three paired RRM1 coordinates.")
    cm, cr = moving.mean(axis=0), reference.mean(axis=0)
    u, singular, vt = np.linalg.svd((moving - cm).T @ (reference - cr))
    if singular[1] <= max(singular[0] * 1e-10, 1e-12):
        raise ValueError("RRM1 对齐至少需要三个非共线的 Cα。")
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    q = u @ vt                           # aligned = xyz @ q + b
    b = cr - cm @ q
    return xyz @ q + b, q, b
