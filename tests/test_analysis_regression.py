"""NP5 integration runs. Set DYNACHRON_ANALYSIS_REFERENCE_DIR to the Step 0 data root."""

import os
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from src.analysis import matching, pipeline
from src.analysis.controls import rigid_control
from src.analysis.cryostar import training
from src.analysis.io import read_library, read_starts, read_targets
from src.analysis.trajectory import load_refined, read_trajectory
from src.analysis.validation import check_trajectory
from src.utils import PROJECT_ROOT, load_config, set_seed


def timed(name, func, *args, **kwargs):
    start = perf_counter()
    result = func(*args, **kwargs)
    print(f"{name}: {perf_counter() - start:.2f}s", flush=True)
    return result


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def test_frame_zero_checks_both_template_order_and_absolute_cc(monkeypatch):
    target = np.zeros((64, 64))
    models = np.zeros((32, 3, 3))
    monkeypatch.setattr(matching, "make_bank", lambda *args: np.zeros((32, 1, 4096)))
    fits = [matching.Fit(i, np.eye(3), np.zeros(2), cc)
            for i, cc in [(13, .50767362), (3, .50333733), (1, .49)]]
    monkeypatch.setattr(matching, "refine", lambda *args, **kwargs: fits)
    assert matching.check_frame_zero(target, models) == fits
    fits[0], fits[1] = fits[1], fits[0]
    with pytest.raises(ValueError):
        matching.check_frame_zero(target, models)
    fits[0], fits[1] = fits[1], fits[0]._replace(cc=.501)
    with pytest.raises(ValueError):
        matching.check_frame_zero(target, models)


def delivery(path):
    header, models = read_trajectory(path)
    assert header["METHOD"] == "CryoSTAR"
    assert [m[0] for m in models] == list(range(150))
    assert all(len(m[1]) == 414 for m in models)
    plots = path.parent / "projections"
    assert len(list(plots.glob("*.png"))) == 150
    for i in range(150):
        with Image.open(plots / f"cryostar_frame_{i:05d}.png") as image:
            image.verify()
    audit = arrays(path.with_name("projection_check.npz"))
    np.testing.assert_array_equal(audit["frame_ids"], np.arange(150))
    assert abs(audit["delta_cc"]).max() <= 1e-4
    assert audit["max_camera_error_A"].max() <= np.sqrt(3) * .0005 + 1e-7
    return audit


@pytest.fixture
def reference():
    value = os.environ.get("DYNACHRON_ANALYSIS_REFERENCE_DIR")
    if not value:
        pytest.skip("Set DYNACHRON_ANALYSIS_REFERENCE_DIR to run the NP5 regression")
    root = Path(value).resolve(strict=True)
    assert (root / "np5.npz").is_file()
    set_seed(42, True)
    return root


def test_np5_cold_and_resume(reference, tmp_path):
    config = load_config("configs/analysis.yaml")
    cfg = config["analysis"]
    cfg.update(device="cpu", output_dir=tmp_path)
    targets = PROJECT_ROOT / cfg["targets"]
    library = reference / "md_ca_library.pdb"
    cfg["library"] = library
    assert sha256(read_targets(targets)[1].tobytes()).hexdigest() == (
        "688eff9f4e60ebc76e450b3f927e07a8be0488042e8cc8c4584e7528fa73d606")
    match = tmp_path / "frame_matches.npz"
    with patch.object(matching, "run_matching", wraps=partial(timed, "match", matching.run_matching)), \
            patch.object(training, "run_star", wraps=partial(timed, "train", training.run_star)), \
            patch.object(pipeline, "export_trajectories",
                         wraps=partial(timed, "export", pipeline.export_trajectories)), \
            patch.object(training, "fit_star_group", wraps=training.fit_star_group) as fit:
        pdb = timed("cold", pipeline.run_analysis, config)["CryoSTAR"]
        assert fit.call_count == 25
    audit = delivery(pdb)
    refined, = tmp_path.glob("cryostar/NP5*/cryostar_refined.npz")
    baseline = arrays(refined)
    assert baseline["coords_A"].shape == (150, 414, 3)
    assert np.isfinite(baseline["coords_A"]).all()
    np.testing.assert_allclose(baseline["cc_step0"], baseline["cc_before"], rtol=0, atol=1e-5)
    print("cold outputs", tmp_path, "max delta", abs(audit["delta_cc"]).max())
    with patch.object(matching, "make_bank", side_effect=AssertionError), \
            patch.object(training, "fit_star_group", side_effect=AssertionError):
        assert timed("warm", pipeline.run_analysis, config)["CryoSTAR"] == pdb
    signature = arrays(match)["signature"].item()
    group = refined.with_name("model_02.npz")
    group.write_bytes(b"truncated")
    with patch.object(training, "fit_star_group", wraps=training.fit_star_group) as fit:
        timed("repair", training.run_star, targets, match, library, tmp_path, signature=signature)
        assert fit.call_count == 1
    for key, value in arrays(refined).items():
        np.testing.assert_array_equal(value, baseline[key])
    changed = timed("changed steps", training.run_star, targets, match, library, tmp_path,
                    signature=signature, steps=1)
    assert changed != refined and arrays(changed)["run_key"] != baseline["run_key"]
    match.write_bytes(b"invalid")
    timed("repair matches", matching.run_matching, targets, library, match)
    assert arrays(match)["signature"].item() == signature
    np.testing.assert_array_equal(arrays(match)["cc"], baseline["cc_before"])
    variant = tmp_path / "variant.npz"
    variant.write_bytes(match.read_bytes())
    timed("changed views", matching.run_matching, targets, library, variant, n_views=16)
    assert arrays(variant)["signature"].item() != signature


def test_np5_control(reference, tmp_path):
    path = timed("control", rigid_control, reference / "md_ca_library.pdb", tmp_path, enabled=True)
    d = arrays(path)
    np.testing.assert_array_equal(d["frame_ids"], np.arange(150))
    for k in ("rrm2_centroid_error_A", "rrm2_angle_error_deg"):
        assert d[k].shape == (150,) and np.isfinite(d[k]).all()
        print(k, np.median(d[k]), d[k].max())
    assert not list(tmp_path.glob("cryostar/NP5*"))


def test_archive_export_and_device_comparison(reference, tmp_path):
    library = reference / "md_ca_library.pdb"
    source = reference / "np5.npz"
    results = reference / "results"
    old_match = results / "frame_matches.npz"
    old = results / "cryostar/NP5_s20_dacb845c49/cryostar_refined.npz"
    old_pdb = results / "trajectories/cryostar_2cceb4838820/cryostar_trajectory.pdb"
    old_audit = old_pdb.with_name("projection_check.npz")
    inputs = [source, library, old_match, old, old_pdb, old_audit]

    def snapshot():
        return [(p.stat().st_mtime_ns, sha256(p.read_bytes()).hexdigest()) for p in inputs]

    before = snapshot()
    assert [digest for _, digest in before] == [
        "756cc32d5782c41057669c60ca6f059cb207d144a32c0ab3e76f7460b33be9c5",
        "76e2c378f0c5569d779fe7a2b549273b3ba886c5600475edd65896b4f87ba6f2",
        "121c4f7ac86fdee36f88e7dc54e9843c12e274b581183e06119550ca6754d786",
        "61310eb06ac60d1df7c9a6406b3b4d32deca28d86f2cb13a0d55eaf290a0033f",
        "eeaec26e94e81cd48687ff6b2115ced384e2f15ad583254b62843337c8ba0b2b",
        "488f0ddb70e840668e9143315c2c6d138bb59eeee70ef5263dbac65856efda97",
    ]
    ids, images = read_targets(source)
    assert sha256(images.tobytes()).hexdigest() == (
        "2df5fb69379c3965888970ba53cd784f0f3e6e45adf0c65f723b9ce2d617311a")
    starts = read_starts(old_match, ids, images, library, 2.7090114, verify_legacy=True)
    cuda = arrays(old)
    for key, values in starts.items():
        np.testing.assert_array_equal(cuda["cc_before" if key == "cc" else key], values)
    track = load_refined(old, "CryoSTAR", ids)
    _, scores, errors = check_trajectory(old_pdb, "CryoSTAR", track, ids, images)
    archived = arrays(old_audit)
    np.testing.assert_allclose(scores, archived["cc_from_pdb"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(errors, archived["max_camera_error_A"], rtol=0, atol=1e-10)
    config = load_config("configs/analysis.yaml")
    config["analysis"].update(mode="export_only", targets=source, output_dir=tmp_path,
                              export={"CryoSTAR": old})
    with patch.object(pipeline, "_train", side_effect=AssertionError):
        pdb = timed("archive export", pipeline.run_analysis, config)["CryoSTAR"]
    audit = delivery(pdb)
    for key in audit:
        print("archive", key, abs(audit[key] - archived[key]).max())
        np.testing.assert_allclose(audit[key], archived[key], rtol=0, atol=1e-8)
    old_header, original = read_trajectory(old_pdb)
    header, exported = read_trajectory(pdb)
    assert old_header == header and len(original) == len(exported)
    for a, b in zip(original, exported):
        assert a[:2] == b[:2] and a[-1] == b[-1]
        np.testing.assert_array_equal(a[2], b[2])
        for i in (3, 4):
            np.testing.assert_allclose(a[i], b[i], rtol=0, atol=1e-10)
    models, keys = read_library(library, with_residues=True)
    path = timed("CPU archived poses", training._train_groups, images, starts, models, keys,
                 tmp_path, label="archive_cpu", library_hash=before[1][1], signature=before[2][1],
                 pixel_a=track.pixel_a, steps=20, batch_size=32, seed=1, lr=1e-4,
                 device="cpu", reuse=False)
    cpu = arrays(path)
    for key in ("frame_ids", "candidate_ids", "pdb_model_ids", "rotations", "shifts_xy_px",
                "frame0_reference_A", "residue_names", "chain_ids", "residue_ids", "insertion_codes"):
        np.testing.assert_array_equal(cpu[key], cuda[key])
    distance = np.linalg.norm(cpu["coords_A"].astype(float) - cuda["coords_A"], axis=2)
    delta = cpu["cc_after"] - cuda["cc_after"]
    comparison = {"frame_ids": ids, "rmsd_A": np.sqrt((distance**2).mean(1)),
                      "max_distance_A": distance.max(1), "cc_cpu": cpu["cc_after"],
                      "cc_cuda": cuda["cc_after"], "delta_cc": delta}
    for key, values in comparison.items():
        assert values.shape == (150,) and np.isfinite(values).all()
        print(key, np.percentile(values, [0, 50, 95, 100]))
    np.savez_compressed(tmp_path / "cpu_vs_cuda.npz", **comparison)
    assert snapshot() == before
