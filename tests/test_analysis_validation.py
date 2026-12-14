"""Disk-based camera checks, shared plot scales and staged publication."""

import numpy as np
import pytest
from PIL import Image

from src.analysis import trajectory, validation
from src.analysis.projection import reproject


@pytest.fixture
def sample(tmp_path, monkeypatch):
    ids = np.arange(2)
    ref = np.array([[0., 0., 0.], [4., 0., 0.], [0., 5., 0.], [4., 2., 5.]])
    xyz = np.stack([ref, ref + .12345])
    rot = np.stack([np.eye(3), np.roll(np.eye(3), 1, axis=0)])
    shifts = np.array([[0., .5], [.3, -.2]])
    predicted = np.stack([reproject(x, r, s, 2.) for x, r, s in zip(xyz, rot, shifts)])
    images = np.roll(predicted, 2, axis=2)
    scores = (predicted * images).sum((1, 2))
    source = tmp_path / "input.npz"
    np.savez(source, frame_ids=ids, coords_A=xyz, frame0_reference_A=ref,
             rotations=rot, shifts_xy_px=shifts, cc_after=scores, pixel_size_A=2.,
             chain_ids=np.full(4, "X"), residue_ids=[104, 105, 176, 192],
             insertion_codes=np.full(4, ""), residue_names=np.full(4, "ALA"))
    monkeypatch.setattr(trajectory, "read_targets", lambda _: (ids, images))
    track = trajectory.load_refined(source, "CryoSTAR", ids)
    path = tmp_path / "test.pdb"
    trajectory.write_trajectory(path, "CryoSTAR", ids, track,
                                trajectory.initial_rrm1(track), "CryoSTAR")
    return source, path, track, ids, images


@pytest.mark.parametrize("old,new", [
    ("METHOD CryoSTAR", "METHOD CryoDyna"),
    ("PIXEL_A 2", "PIXEL_A 3"),
    ("FRAME_ID 0", "FRAME_ID 1"),
    ("CC_AFTER ", "CC_AFTER 1\nREMARK 950 IGNORED "),
    ("CAM_T_A ", "CAM_T_A 8 8 8\nREMARK 950 IGNORED "),
    ("CAM_R1 ", "MISSING "),
    ("ALA X 104", "ALA X 103"),
    ("ENDMDL", ""),
])
def test_reject_damaged_pdb(sample, old, new):
    _, path, track, ids, images = sample
    text = path.read_text("ascii")
    # Exclude the camera equation in the file header.
    header, models = text.split("MODEL ", 1)
    if old.startswith("CAM_"):
        text = header + "MODEL " + models.replace(old, new, 1)
    else:
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="ascii")
    with pytest.raises((ValueError, AssertionError)):
        validation.check_trajectory(path, "CryoSTAR", track, ids, images)


def test_audit_and_failed_reexport(sample, tmp_path, monkeypatch):
    source, _, track, ids, images = sample
    choices = {"CryoSTAR": source}
    path = trajectory.export_trajectories(choices, tmp_path, target_path="test")["CryoSTAR"]
    proj, cc, err = validation.check_trajectory(path, "CryoSTAR", track, ids, images)
    with np.load(path.with_name("projection_check.npz")) as data:
        np.testing.assert_array_equal(data["frame_ids"], ids)
        np.testing.assert_array_equal(data["delta_cc"], cc - track.scores)
        np.testing.assert_array_equal(data["max_camera_error_A"], err)
        np.testing.assert_array_equal(data["gray_limits"], [min(images.min(), proj.min()),
                                                            max(images.max(), proj.max())])
        assert data["residual_limit"] == abs(images - proj).max()
    plots = sorted(path.parent.glob("projections/*.png"))
    assert len(plots) == 2
    for plot in plots:
        with Image.open(plot) as image:
            assert image.mode == "RGB"
            image.verify()
    previous = {p: p.stat().st_mtime_ns for p in path.parent.rglob("*") if p.is_file()}

    def fail(*args):
        raise RuntimeError("render failed")

    monkeypatch.setattr(validation, "comparison_figure", fail)
    with pytest.raises(RuntimeError, match="render failed"):
        trajectory.export_trajectories(choices, tmp_path, target_path="test")
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in previous.items())


def test_wrong_targets_rejected(sample):
    _, path, track, ids, images = sample
    with pytest.raises(ValueError):
        validation.check_trajectory(path, "CryoSTAR", track, ids, -images)
