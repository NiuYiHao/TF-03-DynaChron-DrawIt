"""NP5 projection, geometry and loss regression without a training loop."""

import numpy as np
import pytest
import torch

from src.analysis.cryostar.losses import calc_cor_loss
from src.analysis.cryostar.objective import geometry_loss, geometry_terms, np5_loss
from src.analysis.cryostar.projector import NP5Projector, preflight
from src.analysis.projection import reproject


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("size", [1, 3])
def test_projection_and_backward(device, size):
    ref = np.array([[0., 0., 0.], [4., 0., 0.], [7., 2., 1.], [-32., 31., 0.]])
    edges = geometry_terms(ref, list("AAAA"), [1, 2, 4, 5], device=device)
    projector = NP5Projector(1.).to(device)
    xyz = torch.tensor(ref, device=device, dtype=torch.float32).repeat(size, 1, 1)
    xyz[:, 1, 0] += 0.3
    xyz.requires_grad_()
    rot = torch.eye(3, device=device).repeat(size, 1, 1).requires_grad_()
    shift = torch.full((size, 2), 0.2, device=device, requires_grad=True)
    pred = projector(xyz, rot, shift)
    expected = reproject(xyz[0].detach().cpu().numpy(), np.eye(3), [.2, .2], 1.)
    assert pred.shape == (size, 64, 64)
    np.testing.assert_allclose(pred[0].detach().cpu(), expected, atol=1e-6)
    target = pred.detach().roll(2, -1)
    mu = torch.full((size, 2), 4., device=device, requires_grad=True)
    lv = torch.ones_like(mu, requires_grad=True)
    args = pred, target, xyz, edges, mu, lv
    base = calc_cor_loss(pred[:, None], target[:, None]) + geometry_loss(xyz, edges)
    for step, beta in [(0, 0.), (5000, .25), (20000, .5)]:
        loss = np5_loss(*args, step=step)
        torch.testing.assert_close(loss, base + beta * (14 + np.e) / 8192, rtol=0, atol=1e-7)
    loss.backward()
    for tensor in (xyz, rot, shift, mu, lv):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.norm() > 0


def test_residue_gaps_chains_and_tied_variances():
    ref = np.zeros((4, 3))
    ref[:, 0] = [0, 4, 8, 12]
    edges = geometry_terms(ref, list("AAAB"), [1, 2, 4, 5])
    assert edges[0].T.tolist() == [[0, 1]]
    assert edges[2].T.tolist() == [[0, 2], [1, 2]]
    assert edges[4].T.tolist() == [[0, 2], [1, 2], [1, 3], [2, 3]]
    xyz = torch.tensor(ref, dtype=torch.float32).repeat(2, 1, 1)
    xyz[:, 2, 0] = 7
    assert geometry_loss(xyz, edges).item() == 2  # local 1 + clash 1
    xyz[1, 0, 0] = 2
    assert geometry_loss(xyz, edges).item() == 4  # bond 2 + retained local 1 + clash 1


def test_preflight_partial_batch_and_bad_inputs():
    models = np.array([[[1., 2., 0.], [-2., 1., 1.]]])
    images = np.repeat(reproject(models[0], np.eye(3), [0, 0], 1.)[None], 33, 0)
    starts = {"pdb_model_ids": np.ones(33, int), "rotations": np.tile(np.eye(3), (33, 1, 1)),
                  "shifts_xy_px": np.zeros((33, 2)), "cc": np.ones(33)}
    projector = NP5Projector(1.)
    assert preflight(images, starts, models, projector) < 1e-5
    starts["cc"][-1] = 0
    with pytest.raises(AssertionError):
        preflight(images, starts, models, projector)
    with pytest.raises(ValueError):
        projector(torch.zeros(2, 3, 3), torch.eye(3)[None], torch.zeros(2, 2))
    with pytest.raises(ValueError):
        NP5Projector(0)
