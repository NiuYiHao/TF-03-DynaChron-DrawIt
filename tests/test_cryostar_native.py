"""Regression checks for the upstream definitions, independent of the live notebook."""

import hashlib
import json

import pytest
import torch

from src.analysis.cryostar import CRYOSTAR_SOURCE
from src.analysis.cryostar.deformer import E3Deformer
from src.analysis.cryostar.losses import calc_clash_loss, calc_cor_loss, calc_kl_loss
from src.analysis.cryostar.model import VAE


def test_frozen_source_metadata():
    # Includes the five upstream hashes, attribution, adaptations and license.
    canonical = json.dumps(CRYOSTAR_SOURCE, sort_keys=True).encode()
    assert hashlib.sha256(canonical).hexdigest() == (
        "b2507365db6ca041af5d41205d6bd6f3cf1bb0d662c4c01f3f3be9682f0f2bcb"
    )


@torch.no_grad()
def test_np5_weight_roundtrip_and_forward():
    args = ("MLP", "MLP", 4096, (512, 256, 128, 64, 32), 8,
            (32, 64, 128, 256, 512), 414 * 3, 5, 5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = VAE(*args)
        weights = model.state_dict()
        assert len(weights) == 26
        assert sum(p.numel() for p in model.parameters()) == 3_085_226
        assert weights["encoder.mean_layer.weight"].shape == (8, 32)
        assert weights["decoder.out_layer.weight"].shape == (1242, 512)
        restored = VAE(*args)
        restored.load_state_dict(weights, strict=True)
        images = torch.linspace(-1, 1, 8192).reshape(2, 4096)
        torch.manual_seed(43)
        original = model(images, None)
        torch.manual_seed(43)
        copied = restored(images, None)
        for a, b in zip(original, copied):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        shift, mean, log_var = copied
        assert shift.shape == (2, 1242)
        assert mean.shape == log_var.shape == (2, 8)
        assert torch.count_nonzero(shift) > 0
        torch.nn.init.zeros_(restored.decoder.out_layer.weight)
        torch.nn.init.zeros_(restored.decoder.out_layer.bias)
        coords = torch.arange(1242, dtype=torch.float32).reshape(414, 3)
        initial = E3Deformer().transform(restored.decoder(mean), coords)
        assert torch.equal(initial, coords.expand(2, -1, -1))


def test_deformation_preserves_batch_and_atom_order():
    coords = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    shifts = torch.arange(12).reshape(2, 6)
    moved = E3Deformer().transform(shifts, coords)
    assert moved.shape == (2, 2, 3)
    assert torch.equal(moved[1, 0], torch.tensor([7., 9., 11.]))
    with pytest.raises(AssertionError):
        E3Deformer().transform(shifts[:, :3], coords)


@pytest.mark.parametrize("distance,expected", [(2., 4.), (4., 0.), (5., 0.)])
def test_native_clash_cutoff(distance, expected):
    points = torch.tensor([[[0., 0., 0.], [distance, 0., 0.]]])
    assert calc_clash_loss(points, torch.tensor([[0, 1]])).item() == expected


def test_native_kl_free_bits_and_reductions():
    mean = torch.tensor([[0., 0.], [2., 4.]])
    log_var = torch.zeros_like(mean)
    values = calc_kl_loss(mean, log_var, 3.0, reduction="none")
    assert torch.equal(values, torch.tensor([3., 5.5]))
    assert calc_kl_loss(mean, log_var, 3.0).item() == 4.25


def test_native_correlation_sign_and_scale():
    image = torch.tensor([[[[-1., 1.], [1., -1.]]]])
    expected = 1 / (image.std().item() + 1e-5) ** 2
    assert calc_cor_loss(image, image).item() == pytest.approx(-expected)
    assert calc_cor_loss(image, -image).item() == pytest.approx(expected)
