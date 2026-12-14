"""User-facing summaries and camera-aware validation."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.figures import validation
from src.progress import progress
from src.utils import PROJECT_ROOT, load_config


@pytest.mark.parametrize("kind", ["image", "mask"])
def test_missing_demo_hint(tmp_path, kind):
    config = tmp_path / "missing.yaml"
    if kind == "mask":
        (tmp_path / "images").mkdir()
        Image.new("L", (64, 64)).save(tmp_path / "images/00000.png")
    text = (PROJECT_ROOT / "configs/pipeline.yaml").read_text(encoding="utf8")
    config.write_text(text.replace("data/raw/demo", tmp_path.as_posix()), encoding="utf8")
    with pytest.raises(FileNotFoundError, match=rf"missing {kind} file .*paths.raw_data.*dataset.{kind}_dir"):
        load_config(config)


def test_progress(caplog):
    with caplog.at_level(logging.INFO):
        assert list(progress(range(3), "Matching")) == [0, 1, 2]
    assert "3/3 100%" in caplog.text and "ETA 0.0s" in caplog.text


def test_diversity_distinguishes_coordinates_from_rgb():
    xyz = np.array([[[0., 0., 0.]], [[0., 0., 0.]], [[3., 4., 0.]]])
    stats = validation.diversity(xyz, ["a"] * 3)
    assert stats["unique_pdb_coordinates"] == 2
    assert stats["unique_rgb"] == 1 and stats["max_rgb_repetitions"] == 3
    assert stats["consecutive_rmsd_A"] == [0, 5]


def test_validation_uses_pdb_camera_and_checks_cc(monkeypatch, tmp_path):
    xyz = np.array([[1., 2., 0.], [3., 0., 4.]])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shift = np.array([6., 4., 0.])
    target = validation.project(xyz @ rotation.T + shift, 2.)
    frame = SimpleNamespace(image=target, target=target)
    models = [(7, (), xyz, rotation, shift, 1.)]
    monkeypatch.setattr(validation, "read_trajectory", lambda p: ({"PIXEL_A": 2}, models))
    monkeypatch.setattr(validation, "load_and_preprocess_frame", lambda i, cfg: frame)
    monkeypatch.setattr(validation, "read_frame", lambda *args: np.zeros((4, 4, 3), dtype="uint8"))
    frames = SimpleNamespace(paths={7: None}, render_id="test")
    config = {"figures": {"dpi": 4, "panel_in": 1}}
    validation.validation_report(config, None, frames, [7], tmp_path)
    stats = json.loads((tmp_path / "diversity.json").read_text())
    assert stats["projection_cc"]["7"] == pytest.approx(1.)
    with Image.open(tmp_path / "validation.png") as png:
        assert png.info["FrameIDs"] == "7" and png.info["RenderID"] == "test"
    frame.target = -target
    with pytest.raises(ValueError, match="projection CC"):
        validation.validation_report(config, None, frames, [7], tmp_path)
