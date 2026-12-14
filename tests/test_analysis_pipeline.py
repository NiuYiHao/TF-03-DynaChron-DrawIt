"""Analysis dispatch and mode-specific input contracts."""

from unittest.mock import Mock

import numpy as np
import pytest

from src.analysis import pipeline
from src.utils import load_config


@pytest.fixture
def analysis(tmp_path, monkeypatch):
    config = load_config("configs/analysis.yaml")
    config["analysis"]["output_dir"] = tmp_path
    pdb = tmp_path / "test.pdb"
    np.savez(tmp_path / "projection_check.npz", frame_ids=[0], cc_from_pdb=[.5], delta_cc=[0.])
    export = Mock(return_value={"CryoSTAR": pdb})
    train = Mock(return_value=tmp_path / "current.npz")
    monkeypatch.setattr(pipeline, "export_trajectories", export)
    monkeypatch.setattr(pipeline, "_train", train)
    return config, train, export


def test_default_full_uses_current_outputs(analysis, tmp_path):
    config, train, export = analysis
    del config["analysis"]["mode"]
    targets = tmp_path / "from_preprocessing.npz"
    result = pipeline.run_analysis(config, targets)
    train.assert_called_once_with(config, targets, tmp_path)
    assert export.call_args.args[0] == {"CryoSTAR": train.return_value, "CryoDyna": None}
    assert export.call_args.kwargs["target_path"] == targets
    assert result == export.return_value


def test_export_only_without_library_or_training(analysis, tmp_path):
    config, train, export = analysis
    dyna = tmp_path / "cryo.npz"
    dyna.touch()
    config["analysis"] = {"mode": "export_only", "targets": "input.npz", "output_dir": tmp_path,
                              "export": {"CryoDyna": str(dyna)}}
    pipeline.run_analysis(config)
    train.assert_not_called()
    assert export.call_args.args[0] == {"CryoDyna": dyna}


@pytest.mark.parametrize("invalid", [
    {"mode": "other"}, {"export": {"CryoDyna": "auto"}}, {"rigid_controls": True},
    {"export": {"CryoSTAR": "old.npz"}},
])
def test_invalid_config_aborts_before_training(analysis, invalid):
    config, train, export = analysis
    config["analysis"].update(invalid)
    with pytest.raises(ValueError):
        pipeline.run_analysis(config)
    train.assert_not_called()
    export.assert_not_called()
