"""NP5 input contracts using synthetic data, without the external archive."""

import numpy as np
import pytest

from src.analysis.io import MD_FRAME_IDS, read_library, read_targets


def _targets(count):
    images = np.zeros((count, 64, 64))
    images[:, 0, :2] = [0.5, -0.5]
    images[:, 1, :2] = [-0.5, 0.5]
    return images


def test_sort_preserves_image_pairing(tmp_path):
    path = tmp_path / "frames.npz"
    images = _targets(150).astype(np.float32)
    images[0] *= -1
    np.savez(path, frame_ids=np.arange(149, -1, -1), targets=images)
    ids, targets = read_targets(path)
    np.testing.assert_array_equal(ids, np.arange(150))
    np.testing.assert_array_equal(targets, images[::-1])
    assert targets.dtype == np.float64


def test_subset_requires_explicit_opt_in(tmp_path):
    path = tmp_path / "frames.npz"
    np.savez(path, frame_ids=[0, 75, 149], targets=_targets(3))
    with pytest.raises(ValueError, match="0 through 149"):
        read_targets(path)
    ids, _ = read_targets(path, full_np5=False)
    np.testing.assert_array_equal(ids, [0, 75, 149])


@pytest.mark.parametrize("ids", [[0, 0], [1, 2], [-1, 0], [0.0, 1.0], [[0], [1]]])
def test_invalid_ids(tmp_path, ids):
    path = tmp_path / "bad.npz"
    np.savez(path, frame_ids=ids, targets=_targets(2))
    with pytest.raises(ValueError, match="frame"):
        read_targets(path, full_np5=False)


@pytest.mark.parametrize("error", ["missing", "pickle", "size", "length", "nan", "inf", "mean", "norm"])
def test_invalid_targets(tmp_path, error):
    path = tmp_path / "bad.npz"
    images = _targets(2)
    if error == "missing":
        np.savez(path, frame_ids=[0, 1])
    else:
        if error == "pickle":
            images = images.astype(object)
        elif error == "size":
            images = images[:, :-1]
        elif error == "length":
            images = images[:1]
        elif error in ("nan", "inf"):
            images[1, 0, 0] = float(error)
        elif error == "mean":
            images[1] += 0.001
        else:
            images[1] *= 1.000005
        np.savez(path, frame_ids=[0, 1], targets=images)
    with pytest.raises(ValueError):
        read_targets(path, full_np5=False)


@pytest.fixture(scope="module")
def library():
    # Distinct slopes and offsets make both sorting and centering observable.
    models = []
    for model in range(1, 33):
        atoms = [
            f"ATOM  {i:5d}  CA  GLY X{i:4d}    {i:8.3f}{model:8.3f}{i * model / 10:8.3f}"
            for i in range(1, 415)
        ]
        models.append([f"MODEL     {model:4d}", *atoms, "ENDMDL"])
    return models


def test_library_sorted_centered_and_mapped(tmp_path, library):
    path = tmp_path / "library.pdb"
    path.write_text("\n".join(line for m in reversed(library) for line in m), encoding="ascii")
    coords, keys = read_library(path, with_residues=True)
    assert coords.shape == (32, 414, 3)
    assert keys.shape == (414,)
    assert keys[0] == "GLY X   1 "
    np.testing.assert_allclose(coords.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(coords[:, 0, 2], -206.5 * np.arange(1, 33) / 10)
    np.testing.assert_array_equal(read_library(path), coords)
    np.testing.assert_array_equal(MD_FRAME_IDS, np.arange(32) * 16)
    assert MD_FRAME_IDS[13] == 208


@pytest.mark.parametrize("error", [
    "duplicate_model", "missing_model", "missing_end", "outside", "duplicate_ca",
    "missing_ca", "order", "chain", "insertion", "nan", "inf", "malformed",
])
def test_invalid_library(tmp_path, library, error):
    models = [m.copy() for m in library]
    last = models[-1]
    if error == "duplicate_model":
        last[0] = models[0][0]
    elif error == "missing_model":
        models.pop()
    elif error == "missing_end":
        last.pop()
    elif error == "outside":
        last.append(last[1])
    elif error == "duplicate_ca":
        last[2] = last[1]
    elif error == "missing_ca":
        last.pop(1)
    elif error == "order":
        last[1], last[2] = last[2], last[1]
    elif error == "chain":
        last[1] = last[1][:21] + "Y" + last[1][22:]
    elif error == "insertion":
        last[1] = last[1][:26] + "A" + last[1][27:]
    else:
        last[1] = last[1][:30] + f"{error:>8}" + last[1][38:]
    path = tmp_path / "bad.pdb"
    path.write_text("\n".join(line for m in models for line in m), encoding="ascii")
    with pytest.raises(ValueError):
        read_library(path)
