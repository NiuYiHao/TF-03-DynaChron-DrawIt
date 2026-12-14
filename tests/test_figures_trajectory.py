"""Trajectory discovery and PDB input contracts for notebook 03."""

import numpy as np
import pytest

from src.figures import trajectory


def test_discovery_precedence_and_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(trajectory, "PROJECT_ROOT", tmp_path)
    folder = tmp_path / "outputs/analysis/trajectories"
    with pytest.raises(FileNotFoundError) as missing:
        trajectory.find_trajectory()
    assert str(folder) in str(missing.value)
    assert "*_trajectory.pdb" in str(missing.value)
    a = folder / "run-a/cryostar_trajectory.pdb"
    b = folder / "run-b/cryodyna_trajectory.pdb"
    a.parent.mkdir(parents=True)
    a.touch()
    (folder / "unrelated.pdb").touch()
    assert trajectory.find_trajectory() == a
    b.parent.mkdir()
    b.touch()
    with pytest.raises(ValueError) as ambiguous:
        trajectory.find_trajectory()
    for path in (folder, a, b):
        assert str(path) in str(ambiguous.value)
    monkeypatch.chdir(folder)
    assert trajectory.find_trajectory(specified=b.relative_to(tmp_path)) == b
    assert trajectory.find_trajectory(specified=b, trajectory_path=a) == a
    assert trajectory.find_trajectory(specified="absent.pdb", trajectory_path=a) == a
    b.unlink()
    with pytest.raises(FileNotFoundError, match="absent.pdb"):
        trajectory.find_trajectory(specified="absent.pdb")
    with pytest.raises(FileNotFoundError, match="absent.pdb"):
        trajectory.find_trajectory(specified=a, trajectory_path="absent.pdb")


def atom(num, x, *, alt=" ", chain="X", code=" ", name="GLY"):
    return (f"ATOM      1  CA {alt}{name:>3} {chain}{num:4d}{code}   "
            f"{x:8.3f}{2.:8.3f}{3.:8.3f}\n")


def model(fid, *atoms):
    return f"MODEL        1\nREMARK 950 FRAME_ID {fid}\n" + "".join(atoms) + "ENDMDL\n"


def test_short_unsorted_track_and_alternate_locations(tmp_path):
    path = tmp_path / "short.pdb"
    path.write_text(
        model(37, atom(1, 8, chain="Y"), atom(1, 7, code="B"), atom(1, 6, alt="A", name="HID"))
        + model(5, atom(1, 0, alt="B"), atom(1, 1, name="HID"), atom(1, 2, code="B"),
                atom(1, 3, chain="Y")) + "END\n", encoding="ascii")
    ids, xyz, keys, names = trajectory.read_trajectory(path, with_residue_names=True)
    assert ids.tolist() == [5, 37]
    assert keys == (("X", 1, ""), ("X", 1, "B"), ("Y", 1, ""))
    assert names == ("HID", "GLY", "GLY")
    np.testing.assert_array_equal(xyz[:, :, 0], [[1, 2, 3], [6, 7, 8]])
    assert xyz.dtype == np.float64 and xyz.shape == (2, 3, 3)
    path.write_text(model(75, atom(1, 4)), encoding="ascii")
    ids, xyz, keys = trajectory.read_trajectory(path)
    assert ids.tolist() == [75] and xyz.shape == (1, 1, 3)


CA = atom(1, 1)
FRAME = model(0, CA)


@pytest.mark.parametrize("text", [
    "", CA, "ENDMDL\n", FRAME + FRAME, FRAME.replace("ENDMDL", ""),
    "MODEL        1\n" + FRAME, "REMARK 950 FRAME_ID 1\n" + FRAME,
    FRAME.replace("REMARK 950 FRAME_ID 0\n", ""),
    FRAME.replace("FRAME_ID 0", "FRAME_ID 0\nREMARK 950 FRAME_ID 1"),
    FRAME.replace("FRAME_ID 0", "FRAME_ID 1.5"), model(0), model(0, atom(1, 1, alt="B")),
    model(0, CA, atom(1, 2, alt="A")), model(0, atom(1, float("nan"))),
    model(0, atom(1, float("inf"))), model(0, CA[:45] + "\n"),
    FRAME + model(1, atom(1, 1, name="ALA")), FRAME + model(1, atom(2, 1)),
    model(2, CA, atom(2, 1)) + FRAME, FRAME + "END\n" + model(2, CA),
])
def test_reject_invalid_trajectory(tmp_path, text):
    path = tmp_path / "invalid.pdb"
    path.write_text(text, encoding="ascii")
    with pytest.raises(ValueError):
        trajectory.read_trajectory(path)
