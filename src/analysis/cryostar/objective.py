"""NP5 geometry and objective from notebook 02, separate from upstream primitives."""

import numpy as np
import torch

from .losses import calc_clash_loss, calc_cor_loss, calc_kl_loss
from .projector import as_float


def geometry_terms(ref, chains, numbers, *, device="cpu"):
    """Build fixed residue pairs and reference distances in angstroms."""
    ref, chains, numbers = map(np.asarray, (ref, chains, numbers))
    if ref.shape != (len(ref), 3) or chains.shape != numbers.shape or chains.shape != (len(ref),):
        raise ValueError("Expected one chain and residue number per coordinate.")
    # NP5 每残基一个 Cα。连接与空间邻域均按实际 PDB 残基编号建立。
    i, j = np.triu_indices(len(ref), 1)
    same_chain = chains[i] == chains[j]
    bond = same_chain & (np.abs(numbers[i] - numbers[j]) == 1)
    d0 = np.linalg.norm(ref[i] - ref[j], axis=1)
    near = same_chain & ~bond & (d0 <= 12.0)
    clash = ~bond & (d0 >= 4.0) & (d0 <= 10.0)
    def pairs(mask):
        return torch.as_tensor(np.stack((i[mask], j[mask])), device=device, dtype=torch.long)
    return pairs(bond), as_float(d0[bond], device), pairs(near), as_float(d0[near], device), pairs(clash)


def geometry_loss(xyz, edges):
    bond, d_bond, near, d_near, clash = edges
    def dists(pair):
        return torch.linalg.vector_norm(xyz[:, pair[0]] - xyz[:, pair[1]], dim=-1)
    loss = xyz.new_zeros(())
    if bond.shape[1]:
        loss = loss + (dists(bond) - d_bond).square().mean()
    if near.shape[1]:
        errors = (dists(near) - d_near).square()
        # 单帧组及全相同的方差保留并列邻接对。
        variation = errors.detach().var(dim=0, unbiased=False)
        keep = variation < torch.quantile(variation, 0.8)
        local = errors[:, keep] if keep.any() else errors
        loss = loss + local.mean()
    if clash.shape[1]:
        loss = loss + calc_clash_loss(xyz, clash.T, clash_cutoff=4.0)
    return loss


def np5_loss(pred, batch, xyz, edges, mu, log_var, *, step):
    """Combine correlation, geometry and free-bits KL at a zero-based step."""
    if pred.shape != (len(xyz), 64, 64) or batch.shape != pred.shape:
        raise ValueError("Expected matching (B, 64, 64) images for the coordinate batch.")
    if mu.ndim != 2 or mu.shape != log_var.shape or len(mu) != len(xyz):
        raise ValueError("Expected matching (B, latent_dim) parameters.")
    beta = 0.5 * min(step / 10_000, 1.0)
    return (
        calc_cor_loss(pred[:, None], batch[:, None])
        + geometry_loss(xyz, edges)
        + beta * calc_kl_loss(mu, log_var, free_bits=3.0) / (64 * 64)
    )
