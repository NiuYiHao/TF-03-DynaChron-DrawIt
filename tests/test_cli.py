"""Exercise the public CLI from a fresh Python process."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "main.py", *args], cwd=ROOT, check=False, capture_output=True, text=True
    )


def test_default_only_initializes():
    result = run_cli()
    assert result.returncode == 0, result.stderr
    assert "Initialization successful." in result.stdout
    assert "[Preprocessing]" not in result.stdout


def test_missing_config_returns_error(tmp_path):
    result = run_cli("--config", tmp_path / "missing.yaml")
    assert result.returncode != 0
    assert "missing.yaml" in result.stderr
    assert "Completed successfully." not in result.stdout


@pytest.mark.parametrize("enabled", [True, False])
def test_cli_preprocessing(enabled):
    # Keep inputs on the project drive for project-relative NPZ metadata.
    with TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder)
        config = yaml.safe_load((ROOT / "configs/demo.yaml").read_text(encoding="utf-8"))
        config["paths"].update(raw_data=folder, processed_data=folder, outputs=folder)
        config["dataset"]["frames"]["stop"] = 1
        config["preprocessing"]["preview"].update(enabled=enabled, filename="check.png")
        path = root / "test.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        pixels = np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)
        for kind in ("images", "masks"):
            (root / kind).mkdir()
            Image.fromarray(pixels).save(root / kind / "00000.png")

        result = run_cli("--config", path)
        assert result.returncode == 0, result.stderr
        assert "[Preprocessing] Completed successfully." in result.stdout
        assert "Target shape: (1, 64, 64)" in result.stdout
        with np.load(root / "np5.npz", allow_pickle=False) as data:
            assert data["targets"].shape == (1, 64, 64)
        assert (root / "check.png").exists() == enabled
        assert ("check.png" in result.stdout) == enabled
        if enabled:
            with Image.open(root / "check.png") as preview:
                preview.load()
                assert preview.format == "PNG"
                assert preview.size == (2700, 900)

            # A failed rerun must leave both previously published outputs intact.
            artifacts = [root / "np5.npz", root / "check.png"]
            previous = [file.read_bytes() for file in artifacts]
            Image.new("L", (80, 80)).save(root / "masks/00000.png")
            failed = run_cli("--config", path)
            assert failed.returncode != 0
            assert "no foreground" in failed.stderr
            assert "Completed successfully." not in failed.stdout
            assert [file.read_bytes() for file in artifacts] == previous
