"""Run the actual three-stage command without touching published project results."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from PIL import Image

from src.analysis.trajectory import read_trajectory
from src.utils import PROJECT_ROOT


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(root, config):
    start = perf_counter()
    result = subprocess.run(
        [sys.executable, "main.py", "--config", f"configs/{config}.yaml"], cwd=root,
        env=dict(os.environ, MPLBACKEND="Agg", PYTHONPATH="", PYTHONIOENCODING="utf-8"),
        check=False, capture_output=True, encoding="utf-8", timeout=1800,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    print(config, round(perf_counter() - start, 2), "seconds")
    print("\n".join(line for line in result.stdout.splitlines()
                    if line.startswith(("[Preprocessing]", "[Analysis]", "[Figures]"))))
    return result.stdout


def test_raw_to_figure_cold_and_historical(tmp_path):
    archive = os.environ.get("DYNACHRON_FIGURES_REFERENCE_DIR")
    if not archive:
        pytest.skip("Set DYNACHRON_FIGURES_REFERENCE_DIR for full NP5 integration")
    raw = Path("data/raw/demo")
    inputs = [raw / kind / f"{i:05d}.png" for kind in ("images", "masks") for i in range(150)]
    files = [Path("main.py"), Path("configs/pipeline.yaml"), Path("configs/figures.yaml"),
             raw / "md_ca_library.pdb", *inputs]
    files.extend(p.relative_to(PROJECT_ROOT) for p in (PROJECT_ROOT / "src").rglob("*.py"))
    for rel in files:
        dest = tmp_path / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(PROJECT_ROOT / rel, dest)
    print("raw digest", hashlib.sha256(b"".join(
        bytes.fromhex(_digest(tmp_path / rel)) for rel in inputs)).hexdigest())
    out = tmp_path / "outputs"
    processed = tmp_path / "data/processed/np5.npz"
    assert not out.exists() and not processed.exists()
    cold = _run(tmp_path, "pipeline")
    assert cold.count("Trained MODEL") == 25
    with np.load(processed) as data:
        np.testing.assert_array_equal(data["frame_ids"], np.arange(150))
        assert data["targets"].shape == (150, 64, 64)
    trajectories = out / "analysis/trajectories"
    pdb, = trajectories.glob("*/*_trajectory.pdb")
    assert f"[Figures] Trajectory: {pdb}" in cold
    _, models = read_trajectory(pdb)
    assert [m[0] for m in models] == list(range(150))
    assert all(len(m[1]) == 414 for m in models)
    with np.load(pdb.with_name("projection_check.npz")) as audit:
        assert abs(audit["delta_cc"]).max() <= 1e-4
        assert audit["max_camera_error_A"].max() <= np.sqrt(3) * .0005 + 1e-7
    assert len(list((pdb.parent / "projections").glob("*.png"))) == 150
    plate = out / "figures/trajectory.png"
    with Image.open(plate) as im:
        im.load()
        assert im.size == (2166, 564) and im.info["FrameIDs"] == "0,37,75,112,149"
        assert im.info["Source"] == pdb.name
        signature = im.info["RenderID"]
    frames = out / "frames"
    expected = {p: _digest(p) for p in [plate, *frames.glob("*.png")]}
    assert len(expected) == 151
    print("deliverables", _digest(processed), _digest(pdb), signature, expected[plate])
    standalone = _run(tmp_path, "figures")
    assert "[Analysis]" not in standalone and "[Preprocessing]" not in standalone
    assert all(_digest(p) == v for p, v in expected.items())

    historical = Path(archive).resolve() / "trajectories/cryostar_2cceb4838820/cryostar_trajectory.pdb"
    old = trajectories / "history" / historical.name
    old.parent.mkdir()
    shutil.copyfile(historical, old)
    assert _digest(old) != _digest(pdb)
    shutil.copyfile(Path(archive) / "frames/frame_0.png", frames / "frame_0.png")
    (frames / "frame_999.png").write_bytes(b"stale")
    warm = _run(tmp_path, "pipeline")
    assert warm.count("Reused MODEL") == 25 and "Reusing verified matches" in warm
    assert f"[Figures] Trajectory: {pdb}" in warm
    assert _digest(old) == _digest(historical)
    assert not (frames / "frame_999.png").exists()
    assert all(_digest(p) == v for p, v in expected.items())
    for i in range(150):
        with Image.open(frames / f"frame_{i}.png") as im:
            im.load()
            assert im.info["FrameID"] == str(i) and im.info["RenderID"] == signature
