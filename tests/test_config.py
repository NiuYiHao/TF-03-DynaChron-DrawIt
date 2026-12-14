"""Configuration and input checks independent of local NP5 data."""

from pathlib import Path

import pytest
import yaml
from PIL import Image

from src import utils


@pytest.fixture
def demo(tmp_path, monkeypatch):
    source = utils.PROJECT_ROOT / "configs/demo.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["dataset"]["frames"]["stop"] = 2
    for folder in ("images", "masks"):
        directory = tmp_path / "data/raw/demo" / folder
        directory.mkdir(parents=True)
        for index in range(2):
            Image.new("L", (8, 8)).save(directory / f"{index:05d}.png")
    monkeypatch.setattr(utils, "PROJECT_ROOT", tmp_path)

    def load():
        (tmp_path / "demo.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return utils.load_config("demo.yaml")

    return config, load


def test_default_from_other_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = utils.load_config(Path("configs/default.yaml"))
    assert config["experiment"] == {"seed": 42, "deterministic": True}
    assert "preprocessing" not in config
    assert config["paths"]["outputs"] == utils.PROJECT_ROOT / "outputs"


def test_demo_paths(demo, tmp_path):
    _, load = demo
    config = load()
    assert config["dataset"]["image_dir"] == tmp_path / "data/raw/demo/images"
    assert config["dataset"]["mask_dir"] == tmp_path / "data/raw/demo/masks"
    assert config["paths"]["processed_data"] == tmp_path / "data/processed"


@pytest.mark.parametrize("key,value", [
    ("preprocessing.crop_size", 32),
    ("dataset.frames.step", 0),
    ("dataset.image_pattern", "{bad}.png"),
    ("preprocessing.preview.frame", 2),
    ("preprocessing.filter.sigma_large", 0.5),
    ("preprocessing.normalization.epsilon", -1),
    ("experiment.deterministic", "false"),
])
def test_invalid_setting(demo, key, value):
    config, load = demo
    keys = key.split(".")
    for part in keys[:-1]:
        config = config[part]
    config[keys[-1]] = value
    with pytest.raises(ValueError, match=keys[-1]):
        load()


def test_missing_setting(demo):
    config, load = demo
    del config["paths"]["outputs"]
    with pytest.raises(ValueError, match="paths.outputs"):
        load()


@pytest.mark.parametrize("problem", ["missing", "corrupt", "size"])
def test_checks_last_pair_before_processing(demo, tmp_path, problem):
    _, load = demo
    path = tmp_path / "data/raw/demo/masks/00001.png"
    if problem == "missing":
        path.unlink()
    elif problem == "corrupt":
        path.write_bytes(b"invalid")
    else:
        Image.new("L", (4, 4)).save(path)
    with pytest.raises((FileNotFoundError, ValueError), match="Frame 1"):
        load()
