"""Exercise MODEL-level recovery with small interleaved batches."""

from unittest.mock import patch

import numpy as np
import pytest

from src.analysis.cryostar import training as tr


@pytest.fixture
def run(tmp_path, monkeypatch):
    models = np.array([[[0., 0., 0.], [4., 0., 0.], [8., 1., 1.]],
                       [[0., 0., 0.], [0., 4., 0.], [1., 8., 1.]]])
    keys = np.array(["ALA A   1 ", "ALA A   2 ", "ALA A   3 "])
    ids = np.arange(3)
    serial = np.array([2, 1, 2])
    rot = np.tile(np.eye(3), (3, 1, 1))
    shifts = np.array([[0., .1], [.2, 0.], [.4, .1]])
    images = np.stack([tr.reproject(models[s-1], r, h, 1.)
                       for s, r, h in zip(serial, rot, shifts)])
    starts = {"frame_ids": ids, "pdb_model_ids": serial, "candidate_ids": (serial-1)*16,
                  "rotations": rot, "shifts_xy_px": shifts, "cc": np.ones(3)}
    monkeypatch.setattr(tr, "read_targets", lambda path: (ids, images))
    monkeypatch.setattr(tr, "read_starts", lambda *a, **kw: starts)
    monkeypatch.setattr(tr, "read_library", lambda *a, **kw: (models, keys))
    return lambda **kw: tr.run_star(None, None, __file__, tmp_path, signature="test",
                                    steps=1, pixel_a=1., **kw)


def test_training_resume(run):
    original = tr.fit_star_group
    with patch.object(tr, "fit_star_group", wraps=original) as train:
        path = run()
        assert train.call_count == 2
        with np.load(path) as result:
            np.testing.assert_array_equal(result["pdb_model_ids"], [2, 1, 2])
            np.testing.assert_array_equal(result["frame_ids"], [0, 1, 2])
            coords = result["coords_A"]
        run()
        assert train.call_count == 2
        group = path.parent / "model_02.npz"
        with np.load(group) as saved:
            fields = dict(saved)
        for fault in ("missing", "truncated", "run_key", "frame_ids", "coords_A", "cc_final"):
            bad = fields.copy()
            if fault == "missing":
                group.unlink()
            elif fault == "truncated":
                group.write_bytes(b"PK")
            else:
                if fault == "run_key":
                    bad[fault] = "stale"
                elif fault == "frame_ids":
                    bad[fault] = fields[fault][::-1]
                elif fault == "coords_A":
                    bad[fault] = fields[fault] + 1
                else:
                    bad[fault] = fields[fault] - .2
                    bad["checksum"] = tr._digest(str(bad["run_key"]), bad["frame_ids"],
                                                 bad["coords_A"], bad["cc_step0"], bad[fault])
                np.savez(group, **bad)
            train.reset_mock()
            with np.load(run()) as result:
                np.testing.assert_array_equal(result["coords_A"], coords)
            assert train.call_count == 1 and len(train.call_args.args[0]) == 2
        train.reset_mock()
        assert run(seed=2) != path
        assert train.call_count == 2


def test_partial_write_preserves_previous_archive(tmp_path):
    path = tmp_path / "group.npz"
    tr._save_npz(path, ids=np.arange(3))
    with patch.object(np, "savez_compressed", side_effect=OSError), pytest.raises(OSError):
        tr._save_npz(path, ids=np.arange(4))
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["ids"], np.arange(3))
