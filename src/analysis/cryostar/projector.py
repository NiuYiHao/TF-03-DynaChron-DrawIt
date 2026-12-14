"""Differentiable NP5 projection and starting-score checks from notebook 02."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn

from ...filters import make_super_gaussian_window


class NP5Projector(nn.Module):
    def __init__(self, pixel_a):
        super().__init__()
        self.pixel_a = float(pixel_a)
        if not np.isfinite(self.pixel_a) or self.pixel_a <= 0:
            raise ValueError("pixel_a must be finite and positive.")
        window = make_super_gaussian_window(64, 25.0)
        # 64×64 一维算子包含 SciPy 的 reflect 边界。二维滤波可分为两个方向。
        identity = np.eye(64)
        blur = gaussian_filter1d(identity, 1.0, axis=0, mode="reflect")
        for name, sigma in (("near", 1.2), ("far", 8.0)):
            kernel = gaussian_filter1d(identity, sigma, axis=0, mode="reflect") @ blur
            self.register_buffer(name, torch.tensor(kernel, dtype=torch.float32))
        self.register_buffer("window", torch.tensor(window, dtype=torch.float32))

    def forward(self, xyz_a, rotations, shifts_xy_px):
        """Map (B, N, 3) angstrom coordinates to normalized (B, 64, 64) images."""
        if xyz_a.ndim != 3 or xyz_a.shape[-1] != 3 or not xyz_a.numel():
            raise ValueError("Expected nonempty (B, N, 3) coordinates.")
        if rotations.shape != (len(xyz_a), 3, 3) or shifts_xy_px.shape != (len(xyz_a), 2):
            raise ValueError("Expected matching (B, 3, 3) rotations and (B, 2) shifts.")
        xy = (xyz_a @ rotations.transpose(1, 2))[:, :, :2] / self.pixel_a
        xy = xy + shifts_xy_px[:, None, :] + 31.5
        base = torch.floor(xy).long()
        fx, fy = (xy - base).unbind(-1)
        raster = xyz_a.new_zeros((len(xy), 64 * 64))
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            ix, iy = base[..., 0] + dx, base[..., 1] + dy
            inside = (ix >= 0) & (ix < 64) & (iy >= 0) & (iy < 64)
            weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            index = iy.clamp(0, 63) * 64 + ix.clamp(0, 63)
            raster = raster.scatter_add(1, index, weight * inside)
        raster = raster.reshape(-1, 64, 64)
        filtered = (self.near @ raster @ self.near.T - self.far @ raster @ self.far.T) * self.window
        centered = filtered - filtered.mean(dim=(1, 2), keepdim=True)
        return centered / (torch.linalg.vector_norm(centered, dim=(1, 2), keepdim=True) + 1e-12)


def as_float(array, device):
    return torch.as_tensor(array, dtype=torch.float32, device=device)


@torch.no_grad()
def preflight(images, starts, models, projector):
    """Check all matched CCs in batches and return the maximum absolute error."""
    device = projector.window.device
    if not len(images) or any(len(starts[k]) != len(images)
                              for k in ("cc", "rotations", "shifts_xy_px", "pdb_model_ids")):
        raise ValueError("Expected one start per image.")
    scores = []
    for begin in range(0, len(images), 32):
        rows = slice(begin, begin + 32)
        refs = as_float(models[starts["pdb_model_ids"][rows] - 1], device)
        projected = projector(refs, as_float(starts["rotations"][rows], device), as_float(starts["shifts_xy_px"][rows], device))
        scores.extend((projected * as_float(images[rows], device)).sum((1, 2)).cpu().tolist())
    np.testing.assert_allclose(scores, starts["cc"], atol=1e-5, rtol=0, equal_nan=False,
                               err_msg="起点 CC 与匹配结果有差异，请核对帧号、旋转、位移和像素尺寸")
    return float(np.max(np.abs(np.asarray(scores) - starts["cc"])))
