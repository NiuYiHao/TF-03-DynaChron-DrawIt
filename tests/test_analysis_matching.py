"""Single-frame candidate ranking, pose refinement and visual checks."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.analysis import matching
from src.analysis.projection import make_views, reproject
from src.visualization import plot_frame_zero


def test_shortlist_picks_one_view_per_model_and_preserves_ties():
    bank = np.zeros((4, 3, 4096), dtype=np.float32)
    bank[:, :, 0] = [[4, 5, 5], [6, 6, 0], [1, 2, 3], [2, 3, 0]]
    target = np.zeros((1, 64, 64))
    target[0, 0, 0] = 1
    models, views = matching.shortlist(bank, target)
    expected = np.argsort([[5, 6, 3, 3]], axis=1)[:, -3:][:, ::-1]
    np.testing.assert_array_equal(models, expected)
    np.testing.assert_array_equal(views, np.array([1, 0, 2, 1])[expected])


def test_shortlist_invalid_inputs():
    bank = np.zeros((3, 1, 4096))
    images = np.zeros((1, 64, 64))
    with pytest.raises(ValueError, match="templates"):
        matching.shortlist(bank[:2], images)
    with pytest.raises(ValueError, match="64"):
        matching.shortlist(bank, images[0])
    bank[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        matching.shortlist(bank, images)


def test_powell_settings_and_stable_tie_order(monkeypatch):
    calls = []
    models = np.ones((3, 2, 3))
    views = make_views(3)
    params = np.array([0.1, 0, 0, 1.5, -0.5])

    def minimize(loss, start, method, bounds, options):
        np.testing.assert_array_equal(start, np.zeros(5))
        assert method == "Powell"
        assert bounds == [(-0.5, 0.5)] * 3 + [(-5, 5)] * 2
        assert options == {"maxfev": 100, "xtol": 0.01, "ftol": 0.001}
        calls.append(loss(params))
        return SimpleNamespace(x=params, fun=[-0.2, -0.6, -0.6][len(calls) - 1])

    monkeypatch.setattr(matching, "minimize", minimize)
    fits = matching.refine(
        np.ones((64, 64)), [2, 1, 0], [0, 2, 1], models=models, views=views, pixel_a=2
    )
    assert len(calls) == 3
    assert [f.index for f in fits] == [1, 0, 2]
    delta = Rotation.from_rotvec(params[:3]).as_matrix()
    np.testing.assert_allclose(fits[0].rotation, delta @ views[2])
    np.testing.assert_array_equal(fits[0].shift_xy_px, params[3:])


@pytest.mark.parametrize("ids", [[0, 1], [0, 1, 1], [0, 1, -1], [0, 1, 3]])
def test_invalid_candidates(ids):
    with pytest.raises(ValueError):
        matching.refine(
            np.ones((64, 64)), ids, [0, 0, 0],
            models=np.ones((3, 5, 3)), views=make_views(1), pixel_a=2,
        )


def test_real_powell_rescore_and_preview():
    models = np.random.default_rng(13).normal(size=(3, 20, 3)) * 12
    views = make_views(3)
    target = reproject(models[2], views[1], np.array([0.4, -0.6]), 2)
    fits = matching.refine(
        target, [0, 1, 2], [0, 2, 1], models=models, views=views, pixel_a=2
    )
    assert fits[0].index == 2
    assert fits[0].cc > 0.99
    assert fits[0].cc >= fits[1].cc >= fits[2].cc
    fig = plot_frame_zero(target, fits, models, 2)
    try:
        assert len(fig.axes) == 4
        np.testing.assert_array_equal(fig.axes[0].images[0].get_array(), target)
        for fit, ax in zip(fits, fig.axes[1:]):
            assert np.all(np.abs(fit.shift_xy_px) <= 5)
            np.testing.assert_allclose(np.linalg.det(fit.rotation), 1, atol=1e-12)
            panel = ax.images[0]
            assert panel.get_clim() == fig.axes[0].images[0].get_clim()
            assert ax.get_title() == f"MD {fit.index * 16} · CC {fit.cc:.4f}"
            assert np.sum(target * panel.get_array()) == pytest.approx(fit.cc, abs=1e-8)
    finally:
        plt.close(fig)
