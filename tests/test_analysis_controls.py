"""Known-pose control and isolation from measured NP5 data."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.analysis import controls
from src.analysis.cryostar import training


TRIANGLE = np.array([[1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]])
REF = np.vstack((TRIANGLE, TRIANGLE + [0., 0., 6.]))
NUMBERS = np.array([104, 105, 176, 192, 193, 262])


def test_disabled_control_skips_io(tmp_path):
    with patch.object(controls, "read_library", side_effect=AssertionError):
        assert controls.rigid_control("missing", tmp_path) is None
    assert not list(tmp_path.iterdir())


def test_relative_motion_removes_global_rotation_and_translation():
    moved = REF.copy()
    moved[3:] = TRIANGLE @ Rotation.from_euler("z", 30, degrees=True).as_matrix() + [3, 4, 6]
    coords = np.stack([REF, moved]) @ Rotation.random(random_state=1).as_matrix() + 12
    chains = np.full(6, "X")
    dist, angle = controls._motion_errors(coords, REF, chains, NUMBERS)
    np.testing.assert_allclose(dist, [0, 5], atol=1e-12)
    np.testing.assert_allclose(angle, [0, 30], atol=1e-12)
    chains[-1] = "Y"
    with pytest.raises(ValueError):
        controls._motion_errors(coords, REF, chains, NUMBERS)


def test_control_archive_and_reuse(tmp_path, monkeypatch):
    keys = np.array([f"ALA X{n:4d} " for n in NUMBERS])
    monkeypatch.setattr(controls, "read_library", lambda *a, **kw: (REF[None], keys))
    main = tmp_path / "cryostar" / "NP5_s1_existing" / "cryostar_refined.npz"
    main.parent.mkdir(parents=True)
    main.write_bytes(b"original")
    path = controls.rigid_control(__file__, tmp_path, enabled=True, steps=1)
    assert path.parent.name.startswith("rigid_control_s1_")
    with np.load(path) as data, np.load(path.with_name("cryostar_refined.npz")) as result:
        np.testing.assert_array_equal(data["frame_ids"], np.arange(150))
        np.testing.assert_array_equal(data["reference_A"], REF)
        assert data["run_key"] == result["run_key"]
        assert np.all(data["candidate_ids"] == 0) and np.all(data["shifts_xy_px"] == 0)
        rotations = Rotation.from_matrix(data["rotations"])
        increments = rotations[1:] * rotations[:-1].inv()
        np.testing.assert_allclose(np.rad2deg(increments.magnitude()), 2.4)
        for key in ("rrm2_centroid_error_A", "rrm2_angle_error_deg"):
            assert data[key].shape == (150,) and np.isfinite(data[key]).all()
    with patch.object(training, "fit_star_group", side_effect=AssertionError):
        assert controls.rigid_control(__file__, tmp_path, enabled=True, steps=1) == path
    assert main.read_bytes() == b"original"
