"""Reproject serialized NP5 structures and render a trajectory-wide audit."""

from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from ..progress import progress
from ..visualization import comparison_figure
from .projection import project
from .trajectory import read_trajectory


def check_trajectory(path, method, track, frame_ids, images):
    if images.shape != (len(frame_ids), 64, 64) or not np.isfinite(images).all():
        raise ValueError("Expected one finite 64 x 64 target per frame.")
    header, models = read_trajectory(path)       # 使用磁盘中保留 3 位小数的坐标与 REMARK
    pixel_a = float(header["PIXEL_A"])
    if header["METHOD"] != method or pixel_a != track.pixel_a:
        raise ValueError("PDB 方法名或像素尺寸与优化输入有差异。")
    np.testing.assert_array_equal([m[0] for m in models], frame_ids, err_msg="PDB 原始帧号与影像需一一对应")
    projections = np.empty_like(images)
    cc_pdb, max_xyz_error = np.empty(len(models)), np.empty(len(models))
    for i, (fid, atoms, aligned, r, t, cc_saved) in enumerate(models):
        if atoms != track.residues or not np.isclose(cc_saved, track.scores[i], rtol=0, atol=1e-12):
            raise ValueError(f"帧 {fid} 的残基顺序或优化 CC 需要核对。")
        cam = aligned @ r.T + t
        native_cam = track.coords[i] @ track.rotations[i].T
        native_cam[:, :2] += track.shifts[i] * pixel_a
        err = np.linalg.norm(cam - native_cam, axis=1).max()
        # 各轴最多舍入 0.0005 Å，刚体旋转保持欧氏距离。
        if not np.isfinite(err) or err > np.sqrt(3) * 0.0005 + 1e-7:
            raise ValueError(f"帧 {fid} 成像坐标回读误差 {err:.6g} Å 超出 PDB 舍入范围。")
        native_cc = np.sum(images[i] * project(native_cam, pixel_a))
        if not np.isclose(native_cc, track.scores[i], rtol=0, atol=1e-5):
            raise ValueError(f"帧 {fid} 优化 CC {track.scores[i]:.6f}，原坐标复算 {native_cc:.6f}。")
        projections[i] = project(cam, pixel_a)
        cc_pdb[i] = np.sum(images[i] * projections[i])
        if not np.isclose(cc_pdb[i], track.scores[i], rtol=0, atol=1e-4):
            raise ValueError(f"帧 {fid} 优化 CC {track.scores[i]:.6f}，PDB 回读 {cc_pdb[i]:.6f}。")
        max_xyz_error[i] = err
    return projections, cc_pdb, max_xyz_error


def audit_trajectory(path, method, track, frame_ids, images):
    """Write the audit beside a staged PDB after all frame checks pass."""
    stage = Path(path).parent
    stem = method.lower()
    projections, scores, camera_errors = check_trajectory(path, method, track, frame_ids, images)
    gray = (min(images.min(), projections.min()), max(images.max(), projections.max()))
    diff_limit = max(np.max(np.abs(images - projections)), np.finfo(float).eps)
    plots = stage / "projections"
    plots.mkdir()
    for i, fid in enumerate(progress(frame_ids, "Projection audit")):
        fig = comparison_figure(images[i], projections[i], method, fid, scores[i], gray, diff_limit)
        try:
            with BytesIO() as buffer:
                fig.savefig(buffer, format="png", dpi=300, facecolor="white")
                buffer.seek(0)
                with Image.open(buffer) as png:
                    png.convert("RGB").save(plots / f"{stem}_frame_{fid:05d}.png", dpi=(300, 300))
        finally:
            plt.close(fig)
    delta = scores - track.scores
    audit = "projection_check.npz"
    np.savez_compressed(stage / audit, frame_ids=frame_ids, cc_optimized=track.scores,
                        cc_from_pdb=scores, delta_cc=delta, max_camera_error_A=camera_errors,
                        gray_limits=gray, residual_limit=diff_limit)
    return stage / audit
