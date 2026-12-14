"""Train fixed-pose CryoSTAR groups and resume at validated MODEL boundaries."""

import hashlib
import json
import logging
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
import scipy
import torch
from torch import nn

from ...progress import progress
from ..io import read_library, read_starts, read_targets
from ..projection import reproject
from .deformer import E3Deformer
from .model import VAE
from .objective import geometry_terms, np5_loss
from .projector import NP5Projector, as_float, preflight

_LOG = logging.getLogger(__name__)


def fit_star_group(images, rotations, shifts, ref_a, baseline, chains, numbers, projector,
                   *, steps=20, seed=1, batch_size=32, lr=1e-4):
    """Reset the seed per template and evaluate posterior means at fixed poses."""
    device = projector.window.device
    torch.manual_seed(seed)
    images, rotations, shifts, ref = (
        as_float(x, device) for x in (images, rotations, shifts, ref_a)
    )
    net = VAE("MLP", "MLP", 64 * 64, (512, 256, 128, 64, 32), 8,
              (32, 64, 128, 256, 512), len(ref) * 3, 5, 5).to(device)
    nn.init.zeros_(net.decoder.out_layer.weight)
    nn.init.zeros_(net.decoder.out_layer.bias)
    deformer = E3Deformer()
    edges = geometry_terms(ref_a, chains, numbers, device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)

    @torch.no_grad()
    def evaluate():
        net.eval()
        coords, scores = [], []
        for begin in range(0, len(images), batch_size):
            rows = slice(begin, begin + batch_size)
            latent, _ = net.encode(images[rows].flatten(1), None)
            xyz = deformer.transform(net.decoder(latent), ref)
            pred = projector(xyz, rotations[rows], shifts[rows])
            coords.append(xyz.cpu().numpy())
            scores.append((pred * images[rows]).sum((1, 2)).cpu().numpy())
        return np.concatenate(coords), np.concatenate(scores)

    initial, cc0 = evaluate()
    np.testing.assert_array_equal(initial, np.broadcast_to(ref_a.astype(np.float32), initial.shape))
    np.testing.assert_allclose(cc0, baseline, rtol=0, atol=1e-5)
    net.train()
    for step in range(steps):
        rows = torch.randperm(len(images), device=device)[:batch_size]
        batch = images[rows]
        shift, mu, log_var = net(batch.flatten(1), rows)
        xyz = deformer.transform(shift, ref)
        pred = projector(xyz, rotations[rows], shifts[rows])
        loss = np5_loss(pred, batch, xyz, edges, mu, log_var, step=step)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"第 {step + 1} 步损失异常")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            grad = net.decoder.out_layer.weight.grad
            if grad is None or not torch.isfinite(grad).all().item():
                raise FloatingPointError("请核对坐标解码器与投影损失的梯度连接")
        optimizer.step()
        if (step + 1) % 1000 == 0:
            _LOG.info(f"  {step + 1}/{steps} 步 · loss {loss.item():.5f}")
    final, cc1 = evaluate()
    if not np.isfinite(final).all() or not np.isfinite(cc1).all():
        raise FloatingPointError("请检查最终坐标和 CC")
    return final, cc0, cc1


def _save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        np.savez_compressed(tmp, **arrays)
        with np.load(tmp, allow_pickle=False) as saved:
            for key, value in arrays.items():
                np.testing.assert_array_equal(saved[key], value, strict=True)
        tmp.replace(path)


def _digest(settings, *arrays):
    digest = hashlib.sha256(settings.encode())
    for array in arrays:
        data = np.ascontiguousarray(array)
        digest.update(str((data.dtype.str, data.shape)).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def _check_group(data, rows, images, starts, n_atoms, pixel_a):
    xyz, before, after = data
    for array, shape in zip(data, [(len(rows), n_atoms, 3), (len(rows),), (len(rows),)]):
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError("Invalid group coordinates or scores.")
    scores = np.array([
        np.sum(images[i] * reproject(x.astype(np.float64), starts["rotations"][i],
                                     starts["shifts_xy_px"][i], pixel_a))
        for x, i in zip(xyz, rows)
    ])
    np.testing.assert_allclose(before, starts["cc"][rows], rtol=0, atol=1e-5)
    np.testing.assert_allclose(after, scores, rtol=0, atol=1e-5)
    return scores


def _load_group(path, ids, run_key):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a group NPZ.")  # noqa: TRY004 - invalid cache content triggers recomputation
    with archive as saved:
        np.testing.assert_array_equal(saved["frame_ids"], ids, strict=True)
        if saved["run_key"].item() != run_key:
            raise ValueError("Wrong training signature.")
        data = tuple(saved[k] for k in ("coords_A", "cc_step0", "cc_final"))
        if saved["checksum"].item() != _digest(run_key, ids, *data):
            raise ValueError("Group checksum mismatch.")
        return data


def _validate_options(steps, batch_size, seed, lr):
    if any(type(x) is not int or x < 1 for x in (steps, batch_size)):
        raise ValueError("steps and batch_size must be positive integers.")
    if type(seed) is not int or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected an integer seed and a finite positive learning rate.")


def run_star(target_path, match_path, library, output_dir, *, signature, pixel_a=2.7090114,
             steps=20, batch_size=32, seed=1, lr=1e-4, device="cpu", reuse=True):
    """Train on verified matches. Return the merged NPZ; resume only complete groups."""
    _validate_options(steps, batch_size, seed, lr)
    ids, images = read_targets(target_path)
    library_hash = hashlib.sha256(Path(library).read_bytes()).hexdigest()
    starts = read_starts(match_path, ids, images, library, pixel_a, signature=signature)
    models, residue_keys = read_library(library, with_residues=True)
    return _train_groups(images, starts, models, residue_keys, output_dir, label="NP5",
                         library_hash=library_hash, signature=signature, pixel_a=pixel_a,
                         steps=steps, batch_size=batch_size, seed=seed, lr=lr, device=device,
                         reuse=reuse)


def _train_groups(images, starts, models, residue_keys, output_dir, *, label, library_hash,
                  signature, pixel_a, steps, batch_size, seed, lr, device, reuse):
    """Shared fixed-pose optimization for measured and simulated images."""
    ids = starts["frame_ids"]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    projector = NP5Projector(pixel_a).to(device)
    device = projector.window.device
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    preflight(images, starts, models, projector)
    serial = starts["pdb_model_ids"]
    chains = np.array([key[4] for key in residue_keys])
    numbers = np.array([int(key[5:9]) for key in residue_keys])
    config = {
        "method": "CryoSTAR atom VAE/E3; NP5 projection", "protocol": "NP5-star-v2",
        "steps_per_template": steps, "batch": batch_size, "seed": seed, "lr": lr,
        "pixel_size_A": pixel_a, "torch": str(torch.__version__), "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda": torch.version.cuda, "numpy": np.__version__, "scipy": scipy.__version__,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "threads": torch.get_num_threads(), "tf32": False, "library_sha256": library_hash,
        "match_signature": signature, "training_label": label, "readout": "posterior mean; final step",
    }
    config_text = json.dumps(config, sort_keys=True)
    run_key = _digest(config_text, ids, serial, starts["candidate_ids"], starts["cc"], images,
                      models, starts["rotations"], starts["shifts_xy_px"], residue_keys)
    folder = Path(output_dir) / "cryostar" / f"{label}_s{steps}_{run_key[:10]}"
    coords = np.empty((len(ids), models.shape[1], 3), dtype=np.float32)
    cc0, scores = np.empty(len(ids)), np.empty(len(ids))
    for model_id in progress(np.unique(serial), "Training / cache check"):
        rows = np.flatnonzero(serial == model_id)
        path = folder / f"model_{model_id:02d}.npz"
        check_args = rows, images, starts, models.shape[1], pixel_a
        if reuse and path.is_file():
            try:
                data = _load_group(path, ids[rows], run_key)
                scores[rows] = _check_group(data, *check_args)
            except (ValueError, KeyError, AssertionError, BadZipFile, EOFError, ZlibError) as exc:
                _LOG.warning("Invalid group %s, retraining: %s", path, exc)
            else:
                coords[rows], cc0[rows], _ = data
                _LOG.info("Reused MODEL %d (%d frames)", model_id, len(rows))
                continue
        data = fit_star_group(
            images[rows], starts["rotations"][rows], starts["shifts_xy_px"][rows],
            models[model_id - 1], starts["cc"][rows], chains, numbers, projector,
            steps=steps, batch_size=batch_size, seed=seed, lr=lr,
        )
        scores[rows] = _check_group(data, *check_args)
        coords[rows], cc0[rows], _ = data
        _save_npz(path, frame_ids=ids[rows], run_key=run_key, coords_A=data[0],
                  cc_step0=data[1], cc_final=data[2], checksum=_digest(run_key, ids[rows], *data))
        _LOG.info("Trained MODEL %d (%d frames)", model_id, len(rows))

    filename = folder / "cryostar_refined.npz"
    first = int(np.flatnonzero(ids == 0)[0])
    _save_npz(filename, frame_ids=ids, coords_A=coords, cc_before=starts["cc"], cc_step0=cc0,
              cc_after=scores, candidate_ids=starts["candidate_ids"], pdb_model_ids=serial,
              rotations=starts["rotations"], shifts_xy_px=starts["shifts_xy_px"], pixel_size_A=pixel_a,
              frame0_reference_A=models[serial[first] - 1], chain_ids=chains, residue_ids=numbers,
              residue_names=np.array([key[:3] for key in residue_keys]),
              insertion_codes=np.array([key[9:10].strip() for key in residue_keys]),
              coordinate_system="centered template molecular frame; xyz in angstrom",
              settings=config_text, run_key=run_key, library_sha256=library_hash)
    _LOG.info("%s: %d frames, median CC %.4f -> %.4f", label, len(ids),
              np.median(cc0), np.median(scores))
    spread = max(np.ptp(coords[serial == k], axis=0).max() for k in np.unique(serial))
    _LOG.info("Before PDB export: %d exact coordinate sets, max within-MODEL "
              "coordinate component range %.6g A", len(np.unique(coords, axis=0)), spread)
    return filename
