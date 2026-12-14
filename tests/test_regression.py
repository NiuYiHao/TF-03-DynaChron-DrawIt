"""Regenerate all NP5 frames and compare with the original Notebook 01 export."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from src.preprocessing import run_preprocessing
from src.utils import PROJECT_ROOT, load_config


# Step 0 fingerprint prevents accidentally testing against a new pipeline output.
REFERENCE_SHA256 = "756cc32d5782c41057669c60ca6f059cb207d144a32c0ab3e76f7460b33be9c5"


def test_np5_full_regression():
    reference = os.environ.get("DYNACHRON_REFERENCE_NPZ")
    if not reference:
        pytest.skip("Set DYNACHRON_REFERENCE_NPZ to the original NP5 archive")
    baseline = Path(reference).expanduser()
    assert baseline.is_file(), f"Missing DYNACHRON_REFERENCE_NPZ: {baseline}"
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == REFERENCE_SHA256, (
        "DYNACHRON_REFERENCE_NPZ does not match the Step 0 NP5 archive"
    )
    config = load_config("configs/demo.yaml")
    with TemporaryDirectory() as folder:
        config["paths"]["processed_data"] = Path(folder)
        output = run_preprocessing(config)
        assert output == Path(folder) / "np5.npz"
        _compare_np5(baseline, output, config)


def _compare_np5(baseline: Path, output: Path, config: dict) -> None:
    with np.load(baseline, allow_pickle=False) as old, np.load(output, allow_pickle=False) as new:
        assert set(new.files) == set(old.files)
        np.testing.assert_array_equal(new["frame_ids"], np.arange(150))
        np.testing.assert_array_equal(new["frame_ids"], old["frame_ids"])
        assert new["frame_ids"].dtype == np.int64
        for kind in ("image", "mask"):
            names = f"{kind}_names"
            np.testing.assert_array_equal(new[names], old[names])
            # The demo uses project-relative directories instead of the original absolute paths.
            folder = Path(new[f"{kind}_dir"].item())
            assert not folder.is_absolute()
            assert (PROJECT_ROOT / folder).resolve() == config["dataset"][f"{kind}_dir"].resolve()

        for key in ("centers_xy", "raw", "targets"):
            actual, expected = new[key], old[key]
            assert actual.dtype == expected.dtype == np.float64
            assert actual.shape == ((150, 2) if key == "centers_xy" else (150, 64, 64))
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(
                actual, expected, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=key
            )
            print(f"{key}: max absolute error {np.max(np.abs(actual - expected)):.17g}")

        flat = new["targets"].reshape(150, -1)
        means = flat.mean(axis=1)
        norms = np.linalg.norm(flat, axis=1)
        np.testing.assert_allclose(means, 0, rtol=0, atol=1e-7)
        np.testing.assert_allclose(norms, 1, rtol=0, atol=1e-6)
        print(f"Max absolute mean {np.max(np.abs(means)):.17g}")
        print(f"Max norm error {np.max(np.abs(norms - 1)):.17g}")
