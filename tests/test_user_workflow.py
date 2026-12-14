"""User-facing summaries and camera-aware validation."""

import logging

import pytest
from PIL import Image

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
