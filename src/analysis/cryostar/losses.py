# Copyright 2023 Bytedance Inc.
# SPDX-License-Identifier: Apache-2.0
# DynaChron: regrouped the embedded definitions and made imports explicit.
# See source.py for attribution, upstream paths and the full license.
"""Unmodified CryoSTAR loss primitives, without NP5 loss composition."""
import torch
from torch import linalg as LA


# projects/star/miscs.py
def calc_clash_loss(pred_struc, pair_index, clash_cutoff=4.0):
    pred_dist = pred_struc[:, pair_index]  # bsz, num_pair, 2, 3
    pred_dist = LA.vector_norm(torch.diff(pred_dist, dim=-2), axis=-1).squeeze(-1)  # bsz, num_pair
    possible_clash_dist = pred_dist[pred_dist < clash_cutoff]
    if possible_clash_dist.numel() == 0:
        avg_loss = torch.tensor(0.0).to(pred_struc)
    else:
        possible_clash_loss = (clash_cutoff - possible_clash_dist)**2
        avg_loss = possible_clash_loss.mean()
    return avg_loss


# cryostar/utils/losses.py
def calc_cor_loss(pred_images, gt_images, mask=None):
    if mask is not None:
        pred_images = mask(pred_images)
        gt_images = mask(gt_images)
        pixel_num = mask.num_masked
    else:
        pixel_num = pred_images.shape[-2] * pred_images.shape[-1]

    # b, c, h, w -> b, c, num_pix
    pred_images = pred_images.flatten(start_dim=2)
    gt_images = gt_images.flatten(start_dim=2)

    # b, c
    dots = (pred_images * gt_images).sum(-1)
    # b, c -> b, c
    err = -dots / (gt_images.std(-1) + 1e-5) / (pred_images.std(-1) + 1e-5)
    # b, c -> b -> 1 value
    err = err.sum(-1).mean() / pixel_num
    return err


def calc_kl_loss(mu, log_var, free_bits, reduction="mean"):
    kld_loss = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
    # free bits
    kld_loss = torch.clamp(kld_loss, free_bits)  # (bsz, z-dim)
    kld_loss = torch.mean(kld_loss, dim=1)  # (bsz, )
    if reduction == "mean":
        kld_loss = torch.mean(kld_loss)  # averaged over bsz x z-dim
    elif reduction == "none":
        kld_loss = kld_loss
    else:
        raise NotImplementedError
    return kld_loss
