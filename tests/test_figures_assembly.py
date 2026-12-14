"""Representative frame selection and verified trajectory plates."""

import numpy as np
import pytest
from PIL import Image

from src.figures import assembly
from src.figures.assembly import assemble, choose_frames
from src.figures.rendering import render_frames


def test_np5_default_rounds_half_up():
    np.testing.assert_array_equal(choose_frames(np.arange(150)), [0, 37, 75, 112, 149])


@pytest.mark.parametrize("ids,count,expected", [
    ([42], 5, [42]),
    ([2, 7, 50], 5, [2, 7, 50]),
    ([10, 13, 19, 20, 23, 90], 3, [10, 20, 90]),
    ([3, 2, 1], 1, [1]),
    ([9, 8, 3, 5], np.int64(2), [3, 9]),
])
def test_sample_positions_without_padding(ids, count, expected):
    np.testing.assert_array_equal(choose_frames(ids, count), expected)


def test_requested_original_ids_take_priority_without_mutation():
    request = [149, 7, 42]
    picks = choose_frames([7, 12, 42, 149], count=1, requested=request)
    np.testing.assert_array_equal(picks, [7, 42, 149])
    assert request == [149, 7, 42]


@pytest.mark.parametrize("count", [0, -1, 2.5, True, np.bool_(True), "5", None])
def test_invalid_count(count):
    with pytest.raises(ValueError, match="count"):
        choose_frames([7, 12], count)


@pytest.mark.parametrize("request_ids", [[], [7, 7], [1], [7.0], [True, 7], [[7]], 7])
def test_invalid_request(request_ids):
    with pytest.raises(ValueError):
        choose_frames([7, 12], requested=request_ids)


@pytest.mark.parametrize("ids", [[], [7, 7], [False, 7], [[7]], [1.5]])
def test_invalid_trajectory_ids(ids):
    with pytest.raises(ValueError):
        choose_frames(ids)


@pytest.fixture
def plate_inputs(tmp_path):
    source = tmp_path / "input.pdb"
    ids = [0, 37, 75, 112, 149]
    with source.open("w", encoding="ascii") as f:
        for j, fid in enumerate(ids, 1):
            f.write(f"MODEL     {j:4d}\nREMARK 950 FRAME_ID {fid}\n")
            for i, num in enumerate([104, 105, 192, 193], 1):
                f.write(f"ATOM  {i:5d}  CA  GLY X{num:4d}    "
                        f"{i:8.3f}{j * i:8.3f}{i % 2:8.3f}\n")
            f.write("ENDMDL\n")
    return ids, render_frames(source, tmp_path / "frames"), source, tmp_path / "trajectory.png"


def test_plate_dimensions_colors_and_metadata(plate_inputs):
    ids, frames, source, out = plate_inputs
    assert assemble(ids[::-1], frames, source, out) == out
    with Image.open(out) as image:
        assert image.mode == "RGB" and image.size == (2166, 564)
        assert image.info["FrameIDs"] == "0,37,75,112,149"
        assert image.info["RenderID"] == frames.render_id
        assert image.info["Source"] == source.name
        assert image.info["dpi"] == pytest.approx((300, 300), abs=.013)
        legend = np.asarray(image)[:65]
        for color in ([39, 125, 168], [212, 123, 38]):
            assert np.any(np.all(legend == color, axis=-1))


def test_only_selected_frames_are_read(plate_inputs):
    _, frames, source, out = plate_inputs
    frames.paths[0].unlink()
    assemble([75], frames, source, out)
    with Image.open(out) as image:
        assert image.size == (444, 564)
        assert image.info["FrameIDs"] == "75"


@pytest.mark.parametrize("fault", ["missing", "corrupt", "wrong_id", "wrong_render",
                                   "changed_source", "bad_output", "interrupted"])
def test_failed_assembly_preserves_previous_result(plate_inputs, monkeypatch, fault):
    ids, frames, source, out = plate_inputs
    out.write_bytes(b"previous")
    path = frames.paths[75]
    error = ValueError
    if fault == "missing":
        path.unlink()
        error = FileNotFoundError
    elif fault == "corrupt":
        path.write_bytes(b"broken")
        error = OSError
    elif fault == "wrong_id":
        path.write_bytes(frames.paths[37].read_bytes())
    elif fault == "wrong_render":
        other = render_frames(source, out.parent / "other", palette=["grey", "red", "green"])
        path.write_bytes(other.paths[75].read_bytes())
    elif fault == "changed_source":
        source.write_bytes(b"REMARK different PDB\n" + source.read_bytes())
    elif fault == "bad_output":
        monkeypatch.setattr(assembly, "png_metadata", lambda *a, **kw: None)
    else:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt
        monkeypatch.setattr(Image.Image, "save", interrupt)
        error = KeyboardInterrupt
    with pytest.raises(error):
        assemble(ids, frames, source, out)
    assert out.read_bytes() == b"previous"
