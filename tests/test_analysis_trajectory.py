"""Existing-track export without images, training or projection audit."""

import json

import numpy as np
import pytest

from src.analysis.alignment import align_to_reference
from src.analysis.trajectory import export_trajectories, load_refined, refined_sources


def archive(path, offset=0, reverse=False, **changes):
    ref = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.], [1., 1., 7.]])
    order = slice(None, None, -1 if reverse else 1)
    data = {
        "frame_ids": np.arange(149, -1, -1),
        "coords_A": np.tile(ref[order], (150, 1, 1)),
        "frame0_reference_A": ref[order] + offset,
        "rotations": np.tile(np.eye(3), (150, 1, 1)),
        "shifts_xy_px": np.tile([1., -2.], (150, 1)),
        "cc_after": np.arange(149, -1, -1) / 150,
        "pixel_size_A": 2., "chain_ids": np.full(4, "X"),
        "residue_ids": np.array([104, 104, 176, 192])[order],
        "insertion_codes": np.array(["", "A", "", ""])[order],
        "residue_names": np.full(4, "ALA"),
    }
    data.update(changes)
    np.savez(path, **data)
    return path


def test_reference_choice_and_residue_order(tmp_path):
    star = archive(tmp_path / "star.npz", offset=3)
    dyna = archive(tmp_path / "dyna.npz", offset=8, reverse=True)
    both = export_trajectories({"CryoDyna": dyna, "CryoSTAR": star}, tmp_path)
    solo = export_trajectories({"CryoDyna": dyna}, tmp_path)["CryoDyna"]
    assert len({both["CryoSTAR"].parent, both["CryoDyna"].parent, solo.parent}) == 3
    for path, method, offset in [(solo, "CryoDyna", 8), (both["CryoDyna"], "CryoSTAR", 3)]:
        lines = path.read_text("ascii").splitlines()
        assert f"REFERENCE {method} FRAME 0" in lines[1]
        assert [int(x.split()[-1]) for x in lines if " FRAME_ID " in x] == list(range(150))
        assert lines.count("ENDMDL") == 150 and lines[-1] == "END"
        assert max(map(len, lines)) <= 80
        assert next(x for x in lines if " CC_AFTER " in x).endswith(" 0")
        atoms = [x for x in lines if x.startswith("ATOM")]
        assert len(atoms) == 600 and atoms[2][26] == "A"
        xyz = np.array([float(atoms[0][i:i+8]) for i in (30, 38, 46)])
        np.testing.assert_allclose(xyz, np.array([1., 1., 7.]) + offset)
        t = next(x for x in lines if x.startswith("REMARK 950 CAM_T_A "))
        np.testing.assert_allclose(xyz + np.array(t.split()[3:], float), [3, -3, 7])


def test_ambiguous_sources_and_duplicate_paths(tmp_path):
    for label in ("NP5_a", "NP5_b"):
        folder = tmp_path / "cryostar" / label
        folder.mkdir(parents=True)
        path = archive(folder / "cryostar_refined.npz")
    with pytest.raises(ValueError):
        refined_sources({"CryoSTAR": "auto"}, tmp_path)
    assert refined_sources({"CryoSTAR": path}, tmp_path)["CryoSTAR"] == path.resolve()
    with pytest.raises(ValueError):
        refined_sources({"CryoSTAR": path, "CryoDyna": path}, tmp_path)


@pytest.mark.parametrize("fields", [
    {"settings": json.dumps({"training_label": "rigid_control"})},
    {"settings": json.dumps({"method": "CryoDyna"})},
    {"frame_ids": np.zeros(150, int)},
    {"rotations": np.tile(-np.eye(3), (150, 1, 1))},
    {"insertion_codes": np.full(4, "")},
    {"pixel_size_A": np.nan},
])
def test_reject_incompatible_archive(tmp_path, fields):
    with pytest.raises(ValueError):
        load_refined(archive(tmp_path / "bad.npz", **fields), "CryoSTAR", np.arange(150))


def test_rigid_transform_is_proper_and_invertible():
    xyz = np.array([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.], [5., 4., 3.]])
    aligned, q, b = align_to_reference(xyz, [0, 1, 2], -xyz[:3])
    assert np.linalg.det(q) == pytest.approx(1)
    np.testing.assert_allclose((aligned - b) @ q.T, xyz, atol=1e-12)
    with pytest.raises(ValueError):
        align_to_reference(xyz, [0, 1, 2], np.zeros((3, 3)))
