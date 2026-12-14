"""Full RGB regression against the frozen, pre-refactor notebook in Git."""

import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.figures.camera import common_view
from src.figures.domains import identify_domains
from src.figures.pipeline import run_figures
from src.figures.trajectory import read_trajectory
from src.utils import PROJECT_ROOT, load_config


@pytest.fixture(scope="module")
def reference():
    folder = os.environ.get("DYNACHRON_FIGURES_REFERENCE_DIR")
    if not folder:
        pytest.skip("Set DYNACHRON_FIGURES_REFERENCE_DIR to the archived results directory")
    root = Path(folder).resolve(strict=True)
    # Only run the reviewed definitions from Step 0. Never execute notebook save cells.
    raw = subprocess.check_output(
        ["git", "cat-file", "blob", "380badf0a7f70cc4fd8ebe7f71478905037be12a"],
        cwd=PROJECT_ROOT,
    )
    if sha256(raw).hexdigest() != "2aa0b823b2180ca622fdd57048633e5d114ff011c92b923d99b1b2e92a99f87b":
        pytest.fail("Unexpected original notebook hash")
    return root, json.loads(raw)["cells"]


def _original(cells, source):
    original = {}
    for idx in (2, 4, 7, 8, 11, 12):
        exec("".join(cells[idx]["source"]), original)  # noqa: S102 - notebook hash verified by reference fixture
    ids, xyz, keys = original["read_trajectory"](source)
    original.update(trajectory_path=source, frame_ids=ids, coords=xyz, residue_ids=keys)
    geometry = "".join(cells[9]["source"]).split("frames_dir =", 1)[0]
    exec(geometry, original)  # noqa: S102 - notebook hash verified by reference fixture
    return original


def _rgb_difference(left, right):
    diff = np.abs(np.asarray(left, dtype=int) - np.asarray(right, dtype=int))
    return np.count_nonzero(diff.any(axis=2)), diff.max()


@pytest.mark.parametrize("archived", [True, False], ids=["frozen", "new"])
def test_full_figure_regression(reference, tmp_path, archived):
    root, cells = reference
    if archived:
        source = root / "trajectories/cryostar_2cceb4838820/cryostar_trajectory.pdb"
        expected = "eeaec26e94e81cd48687ff6b2115ced384e2f15ad583254b62843337c8ba0b2b"
        render_id = "f9f16dbe1e7d34a22ecd5a6a3960106da8013d5ac8acdb840209ca92200037a3"
    else:
        source = PROJECT_ROOT / "outputs/analysis/trajectories/cryostar_55605d10a475/cryostar_trajectory.pdb"
        expected = "09141a02facc583e069e753be6cb107ead1e3c1696745bcc4892bc948f0c1ac8"
        render_id = "644c65577da8ceeb4eaafdb3641146662a57c0c72b4eca2dec030d0bca8f893e"
    assert sha256(source.read_bytes()).hexdigest() == expected
    old = _original(cells, source)
    ids, xyz, keys = read_trajectory(source)
    domains = identify_domains(keys)
    points, limit = common_view(xyz, domains.rrm1, domains.rrm2)
    np.testing.assert_array_equal(ids, np.arange(150))
    np.testing.assert_array_equal(old["domains"], domains.labels)
    np.testing.assert_allclose(old["projected"], points, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(old["limit"], limit, rtol=1e-12, atol=1e-12)
    assert render_id == old["render_id"]

    config = load_config("configs/figures.yaml")
    # Keep the frozen frame regression on the original gray.
    config["figures"]["palette"][0] = "#C9CFD2"
    config["paths"]["outputs"] = tmp_path
    plate = run_figures(config, source)
    frames = tmp_path / "frames"
    assert len(list(frames.glob("*.png"))) == 150
    matched_files = 0
    for fid, projected in zip(ids, old["projected"], strict=True):
        name = f"frame_{fid}.png"
        original = old["draw_frame"](projected, old["domains"], old["edges"], old["limit"])
        with Image.open(frames / name) as image:
            assert image.mode == "RGB" and image.size == (420, 420)
            assert image.info["FrameID"] == str(fid) and image.info["RenderID"] == render_id
            assert _rgb_difference(original, image) == (0, 0), fid
            if archived:
                baseline = root / "frames" / name
                with Image.open(baseline) as frozen:
                    assert image.info == frozen.info
                    assert _rgb_difference(frozen, image) == (0, 0), fid
                matched_files += baseline.read_bytes() == (frames / name).read_bytes()
    # Pin the redesigned plate independently of PNG metadata/compression.
    expected_rgb = (
        "3349ad4b0e79b068be5e05152a42f82ff483b2e4c2abc51ad309bf6186ba56fd" if archived else
        "285b89fbce42bb2d6700555c993a720a729a930b6f5c996b5e81b47715107846"
    )
    with Image.open(plate) as image:
        assert sha256(image.tobytes()).hexdigest() == expected_rgb
        pixels = np.asarray(image)
        for panel in np.array_split(pixels[75:-65], 5, axis=1):
            assert np.any(np.all(panel == [39, 125, 168], axis=-1))
            assert np.any(np.all(panel == [212, 123, 38], axis=-1))
        assert image.info["FrameIDs"] == "0,37,75,112,149"
        assert image.info["Source"] == source.name and image.info["RenderID"] == render_id
        assert image.size == (2166, 564) and image.mode == "RGB"
        if archived:
            baseline = root / "figures/trajectory.png"
            assert sha256(baseline.read_bytes()).hexdigest() == (
                "473aa841dfd4d23e783c2af99c345b9b61e681d32800c489b3b98558456eb8e1")
            with Image.open(baseline) as frozen:
                assert frozen.info == image.info
                print("Historical frames byte-identical:", matched_files,
                      "plate pixel count and max difference:", _rgb_difference(frozen, image))
    print(source, limit, sha256(plate.read_bytes()).hexdigest())
