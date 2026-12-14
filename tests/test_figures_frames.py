"""Frame provenance, round-trip validation and interrupted publication."""

from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from src.figures import rendering


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "short.pdb"
    with path.open("w", encoding="ascii") as out:
        for serial, fid in enumerate([42, 7], 1):
            out.write(f"MODEL     {serial:4d}\nREMARK 950 FRAME_ID {fid}\n")
            for n in range(1, 5):
                out.write(f"ATOM  {n:5d}  CA  ALA X{n:4d}    "
                          f"{n:8.3f}{n % 2:8.3f}{fid:8.3f}\n")
            out.write("ENDMDL\n")
    return path


def render(path, **changes):
    options = {"rrm1": ("X", 1, 2), "rrm2": ("X", 3, 4)}
    options.update(changes)
    return rendering.render_frames(path, path.parent / "frames", **options)


def snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_manifest_uses_original_ids_and_ignores_stale_frames(source):
    folder = source.parent / "frames"
    folder.mkdir()
    (folder / "frame_3.png").write_bytes(b"stale")
    (folder / "other.png").write_bytes(b"unrelated")
    result = render(source)
    parameters = (("X", 1, 2), ("X", 3, 4), list(rendering.PALETTE), 300, 1.4, "orthographic-v1")
    assert result.render_id == sha256(source.read_bytes() + repr(parameters).encode()).hexdigest()
    assert list(result.paths) == [7, 42]
    assert not (folder / "frame_3.png").exists()
    assert (folder / "other.png").read_bytes() == b"unrelated"
    for fid, path in result.paths.items():
        assert path.name == f"frame_{fid}.png"
        with Image.open(path) as im:
            assert im.info["FrameID"] == str(fid)
            assert im.info["RenderID"] == result.render_id
            assert im.info["dpi"] == pytest.approx((300, 300), abs=.013)
            assert im.mode == "RGB" and im.size == (420, 420)


@pytest.mark.parametrize("change", [
    {"rrm1": ("X", 1, 1)}, {"rrm2": ("X", 4, 4)}, {"dpi": 200},
    {"panel_in": 1.5}, {"palette": ["gray", "blue", "orange"]}, {},
])
def test_signature_tracks_render_inputs(source, change):
    original = render(source)
    if not change:
        source.write_bytes(b"REMARK changed source\n" + source.read_bytes())
    assert render(source, **change).render_id != original.render_id


def test_isolated_atom_uses_distinct_renderer_version(source):
    lines = source.read_text("ascii").splitlines(keepends=True)
    source.write_text("".join(s for s in lines if not s.startswith("ATOM      2 ")), "ascii")
    result = render(source)
    parameters = (("X", 1, 2), ("X", 3, 4), list(rendering.PALETTE), 300, 1.4,
                  "orthographic-v2-isolated")
    assert result.render_id == sha256(source.read_bytes() + repr(parameters).encode()).hexdigest()


@pytest.mark.parametrize("field", ["FrameID", "RenderID", "dpi", "size"])
def test_reject_wrong_frame_metadata_and_dimensions(source, field):
    result = render(source)
    args = {"fid": 7, "render_id": result.render_id, "dpi": 300, "side": 420}
    key, value = {"FrameID": ("fid", 42), "RenderID": ("render_id", "different"),
                  "dpi": ("dpi", 96), "size": ("side", 419)}[field]
    args[key] = value
    with pytest.raises(ValueError):
        rendering.read_frame(result.paths[7], **args)


def test_interrupted_render_never_publishes_partial_set(source, monkeypatch):
    folder = source.parent / "frames"
    draw = rendering.draw_frame
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return draw(*args, **kwargs)

    monkeypatch.setattr(rendering, "draw_frame", interrupt)
    with pytest.raises(KeyboardInterrupt):
        render(source)
    assert not folder.exists()
    assert list(source.parent.iterdir()) == [source]


@pytest.mark.parametrize("failure", ["metadata", "render", "publish", "source"])
def test_failure_preserves_existing_frames(source, monkeypatch, failure):
    render(source)
    folder = source.parent / "frames"
    before = snapshot(folder)
    original_rename = Path.rename
    original_draw = rendering.draw_frame

    def bad_rename(path, target):
        if target == folder and path.name == "frames":
            raise PermissionError("simulated failure")
        return original_rename(path, target)

    def bad_draw(*args, **kwargs):
        if failure == "render":
            raise KeyboardInterrupt
        source.write_bytes(b"REMARK changed\n" + source.read_bytes())
        return original_draw(*args, **kwargs)

    if failure == "metadata":
        monkeypatch.setattr(rendering, "png_metadata", lambda *a, **kw: None)
    elif failure == "publish":
        monkeypatch.setattr(Path, "rename", bad_rename)
    else:
        monkeypatch.setattr(rendering, "draw_frame", bad_draw)
    error = {"publish": PermissionError, "render": KeyboardInterrupt}.get(failure, ValueError)
    with pytest.raises(error):
        render(source, dpi=100)
    assert snapshot(folder) == before
    assert set(source.parent.iterdir()) == {source, folder}
