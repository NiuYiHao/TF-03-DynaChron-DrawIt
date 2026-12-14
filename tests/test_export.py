"""Batch preprocessing and safe NPZ publication."""

import numpy as np
import pytest
from PIL import Image

from src import preprocessing as prep


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "PROJECT_ROOT", tmp_path)
    for folder in ("images", "masks"):
        (tmp_path / "raw" / folder).mkdir(parents=True)
    for i in (0, 2):
        pixels = np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)
        mask = np.zeros_like(pixels)
        mask[35, 40 + i] = 255
        Image.fromarray(pixels).save(tmp_path / f"raw/images/{i:05d}.png")
        Image.fromarray(mask).save(tmp_path / f"raw/masks/m{i}.png")
    return {
        "paths": {"raw_data": "raw", "processed_data": "processed"},
        "dataset": {
            "name": "test",
            "image_dir": "images",
            "mask_dir": "masks",
            "image_pattern": "{frame:05d}.png",
            "mask_pattern": "m{frame}.png",
            "frames": {"start": 0, "stop": 4, "step": 2},
        },
    }


def test_export_round_trip_and_repeat(config, tmp_path):
    output = prep.run_preprocessing(config)
    assert output == tmp_path / "processed/test.npz"
    with np.load(output, allow_pickle=False) as data:
        assert len(data.files) == 8
        np.testing.assert_array_equal(data["frame_ids"], [0, 2])
        np.testing.assert_array_equal(data["centers_xy"], [[40, 35], [42, 35]])
        assert data["image_dir"].item() == "raw/images"
        assert data["mask_dir"].item() == "raw/masks"
        np.testing.assert_array_equal(data["image_names"], ["00000.png", "00002.png"])
        np.testing.assert_array_equal(data["mask_names"], ["m0.png", "m2.png"])
        for index, frame in enumerate([0, 2]):
            result = prep.load_and_preprocess_frame(frame, config)
            np.testing.assert_array_equal(data["raw"][index], result.crop)
            np.testing.assert_array_equal(data["targets"][index], result.target)
        expected = dict(data)
    prep.run_preprocessing(config)
    with np.load(output, allow_pickle=False) as data:
        for key, value in expected.items():
            np.testing.assert_array_equal(data[key], value)


@pytest.mark.parametrize("ids", [[], [1], [-1, 0], [0, 0], [0, 2, 1], [0, 1.5], [False]])
def test_invalid_frame_ids(config, ids):
    with pytest.raises(ValueError, match="frame IDs|Frame IDs"):
        prep.export_frames(ids, config, "test.npz")


def test_invalid_output_and_size(config):
    with pytest.raises(ValueError, match="npz"):
        prep.export_frames([0], config, "test.npy")
    config["preprocessing"] = {"crop_size": 32}
    with pytest.raises(ValueError, match="64"):
        prep.run_preprocessing(config)


@pytest.mark.parametrize("failure", ["write", "verify", "missing", "normalization"])
def test_failed_export_preserves_previous_file(config, monkeypatch, failure):
    output = prep.run_preprocessing(config)
    previous = output.read_bytes()
    save = np.savez_compressed

    def broken_save(path, **arrays):
        if failure == "write":
            raise OSError("simulated write error")
        arrays["targets"] = -arrays["targets"]
        save(path, **arrays)

    if failure == "missing":
        config["dataset"]["frames"]["step"] = 1
    elif failure == "normalization":
        config["preprocessing"] = {"normalization": {"epsilon": 1e6}}
    else:
        monkeypatch.setattr(np, "savez_compressed", broken_save)
    with pytest.raises((OSError, ValueError)):
        prep.run_preprocessing(config)
    assert output.read_bytes() == previous
    assert list(output.parent.iterdir()) == [output]
