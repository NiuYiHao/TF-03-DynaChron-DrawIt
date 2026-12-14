"""Exercise the figures command without raw images, candidate library or training."""

import subprocess
import sys

import pytest
import yaml
from PIL import Image

from src.figures.pipeline import run_figures
from src.utils import PROJECT_ROOT, load_config


@pytest.fixture
def case(tmp_path):
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/figures.yaml").read_text("utf8"))
    cfg["paths"]["outputs"] = str(tmp_path)
    cfg["figures"]["show_ids"] = [70, 3]
    folder = tmp_path / "analysis/trajectories"
    folder.mkdir(parents=True)
    pdb = folder / "new_trajectory.pdb"
    with pdb.open("w", encoding="ascii") as f:
        for n, fid in enumerate([3, 15, 70], 1):
            f.write(f"MODEL     {n:4d}\nREMARK 950 FRAME_ID {fid}\n")
            for i, num in enumerate([104, 105, 192, 193], 1):
                f.write(f"ATOM  {i:5d}  CA  GLY X{num:4d}    "
                        f"{i:8.3f}{n * i:8.3f}{i % 2:8.3f}\n")
            f.write("ENDMDL\n")
    (folder / "old_trajectory.pdb").write_bytes(b"invalid historical file")
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    return path, pdb


def test_explicit_cli_and_ambiguous_failure(case):
    config, pdb = case
    args = [sys.executable, str(PROJECT_ROOT / "main.py"), "--config", str(config)]
    result = subprocess.run([*args, "--trajectory-pdb", str(pdb)], cwd=config.parent,
                            check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Frames: 3; selected: [3, 70]" in result.stdout
    assert "[Analysis]" not in result.stdout and "[Preprocessing]" not in result.stdout
    output = config.parent / "figures/trajectory.png"
    before = output.read_bytes()
    with Image.open(output) as image:
        assert image.info["FrameIDs"] == "3,70" and image.info["Source"] == pdb.name
    failure = subprocess.run(args, cwd=config.parent, check=False, capture_output=True, text=True)
    assert failure.returncode == 1 and "Multiple trajectories" in failure.stderr
    assert output.read_bytes() == before


def test_configured_and_upstream_trajectory(case):
    path, pdb = case
    cfg = load_config(path)
    cfg["figures"]["trajectory_pdb"] = str(pdb)
    result = run_figures(cfg)
    cfg["figures"]["trajectory_pdb"] = "missing.pdb"
    assert run_figures(cfg, pdb) == result
    with pytest.raises(FileNotFoundError):
        run_figures(cfg)
