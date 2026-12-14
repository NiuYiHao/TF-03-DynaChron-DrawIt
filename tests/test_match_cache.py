"""Cache invalidation, read-only legacy verification and atomic publication."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.analysis import io, matching


@pytest.fixture
def case(tmp_path, monkeypatch):
    # Keep input checks and cache I/O real, replacing expensive numerical steps.
    library = tmp_path / "library.pdb"
    library.write_bytes(b"fixture")
    source = tmp_path / "targets.npz"
    output = tmp_path / "frame_matches.npz"
    targets = np.zeros((150, 64, 64))
    targets[:, :2, :2] = [[0.5, -0.5], [-0.5, 0.5]]
    np.savez(source, frame_ids=np.arange(150), targets=targets)
    calls = []
    models = np.zeros((32, 1, 3))
    monkeypatch.setattr(io, "read_library", lambda path: models)
    monkeypatch.setattr(matching, "read_library", lambda path: models)
    monkeypatch.setattr(io, "reproject", lambda *args, **kwargs: targets[0])

    def bank(*args, **kwargs):
        calls.append(1)
        return np.zeros((3, 1, 4096))

    def refine(target, *args, **kwargs):
        return [matching.Fit(0, np.eye(3), np.zeros(2), np.sum(target * targets[0]))]

    monkeypatch.setattr(matching, "make_bank", bank)
    monkeypatch.setattr(matching, "refine", refine)
    run = lambda **kwargs: matching.run_matching(source, library, output, **kwargs)
    run()
    with np.load(output, allow_pickle=False) as data:
        arrays = dict(data)
    return SimpleNamespace(run=run, calls=calls, output=output, arrays=arrays,
                           library=library, targets=targets, source=source)


def test_hit_and_forced_recompute(case):
    case.run()
    assert len(case.calls) == 1
    case.run(reuse=False)
    assert len(case.calls) == 2


@pytest.mark.parametrize("options", [
    {"pixel_a": 3.0}, {"seed": 2}, {"n_views": 4}, {"window_radius": 22},
])
def test_parameter_change_rebuilds(case, options):
    case.run(**options)
    case.run(**options)
    assert len(case.calls) == 2


def test_changed_data_and_library_rebuild(case):
    case.library.write_bytes(b"other")
    case.run()
    case.targets[1] *= -1
    np.savez(case.source, frame_ids=np.arange(150), targets=case.targets)
    case.run()
    assert len(case.calls) == 3


@pytest.mark.parametrize("key", [
    "frame_ids", "candidate_ids", "pdb_model_ids", "rotations", "shifts_xy_px",
    "cc", "signature", "targets_sha256", "library_sha256", "pixel_size_A",
])
def test_tampering_triggers_rebuild(case, key):
    value = case.arrays[key].copy()
    if key == "rotations":
        value[0, 0, 0] = -1  # Orthogonal reflection, not a rotation.
    elif value.dtype.kind == "U":
        value[...] = "wrong"
    else:
        value.flat[0] += 10
    np.savez(case.output, **{**case.arrays, key: value})
    case.run()
    assert len(case.calls) == 2
    with np.load(case.output, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved[key], case.arrays[key])


def test_corrupt_file_rebuilt(case):
    case.output.write_bytes(b"not an npz")
    case.run()
    assert len(case.calls) == 2


def test_legacy_requires_explicit_verification(case):
    del case.arrays["signature"], case.arrays["targets_sha256"]
    np.savez(case.output, **case.arrays)
    original = case.output.read_bytes()
    with pytest.raises(io.LegacyMatchError):
        case.run()
    args = case.output, np.arange(150), case.targets, case.library, 2.7090114
    assert len(io.read_starts(*args, verify_legacy=True)["cc"]) == 150
    assert case.output.read_bytes() == original
    case.arrays["cc"][-1] += 0.01
    np.savez(case.output, **case.arrays)
    with pytest.raises(ValueError, match="frame 149"):
        io.read_starts(*args, verify_legacy=True)


def test_failed_readback_preserves_previous_cache(case, monkeypatch):
    original = case.output.read_bytes()
    save = np.savez_compressed

    def corrupt(path, **arrays):
        arrays["cc"][0] += 0.1
        save(path, **arrays)

    monkeypatch.setattr(np, "savez_compressed", corrupt)
    with pytest.raises(ValueError, match="CC mismatch"):
        case.run(seed=99)
    assert case.output.read_bytes() == original
