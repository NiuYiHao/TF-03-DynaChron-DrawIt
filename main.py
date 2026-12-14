"""Main entry point for DynaChron."""

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml


def _run_preprocessing(config: dict) -> Path:
    import numpy as np

    from src.preprocessing import (
        PROJECT_ROOT,
        load_and_preprocess_frame,
        run_preprocessing,
    )

    log = logging.getLogger("Preprocessing")
    dataset = config["dataset"]
    frames = range(
        dataset["frames"]["start"], dataset["frames"]["stop"], dataset["frames"]["step"]
    )
    log.info("Starting...")
    log.info("Dataset: %s", dataset["name"])
    log.info("Processing %d frames", len(frames))
    output = run_preprocessing(config)
    with np.load(output, allow_pickle=False) as data:
        shape = data["targets"].shape
        if shape != (len(frames), 64, 64) or not np.array_equal(data["frame_ids"], frames):
            raise ValueError(f"Unexpected frame IDs or target shape in {output}")
    log.info("Target shape: %s", shape)
    log.info("Saved: %s", _display_path(output, PROJECT_ROOT))

    preview = config["preprocessing"]["preview"]
    if preview["enabled"]:
        import matplotlib
        from PIL import Image

        matplotlib.use("Agg")
        from src.visualization import save_preprocessing_preview

        frame = preview["frame"]
        result = load_and_preprocess_frame(frame, config)
        path = config["paths"]["outputs"] / preview["filename"]
        save_preprocessing_preview(result, path, frame)
        with Image.open(path) as image:
            image.verify()
        log.info("Saved: %s", _display_path(path, PROJECT_ROOT))
    log.info("Completed successfully.")
    return output


def _display_path(path: Path, root: Path) -> str:
    return (path.relative_to(root) if path.is_relative_to(root) else path).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DynaChron experiment runner"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )

    parser.add_argument("--analysis-mode", choices=("full", "export_only"),
                        help="Override analysis.mode for this run")
    parser.add_argument("--trajectory-pdb", type=Path,
                        help="Select an existing PDB for standalone figures")
    args = parser.parse_args()

    # Select MKL's runtime before NumPy loads to avoid a conflict with PyTorch.
    if os.name == "nt":
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

    from src.utils import load_config, set_seed

    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s", stream=sys.stdout)
    try:
        config = load_config(args.config)
        if "figures" in config and not isinstance(config["figures"], dict):
            raise ValueError("figures must be a mapping")
        if args.trajectory_pdb is not None:
            if "analysis" in config or "figures" not in config:
                raise ValueError("--trajectory-pdb requires a standalone figures configuration")
            config["figures"]["trajectory_pdb"] = args.trajectory_pdb
        if "analysis" in config and not isinstance(config["analysis"], dict):
            raise ValueError("analysis must be a mapping")
        if args.analysis_mode:
            if "analysis" not in config:
                raise ValueError("--analysis-mode requires an analysis configuration")
            config["analysis"]["mode"] = args.analysis_mode
        seed = config["experiment"]["seed"]
        deterministic = config["experiment"]["deterministic"]
        initialize_only = not {"preprocessing", "analysis", "figures"}.intersection(config)
        train = "analysis" in config and config["analysis"].get("mode") != "export_only"
        if initialize_only or "preprocessing" in config or train:
            set_seed(seed=seed, deterministic=deterministic)

        print("=" * 50)
        print(f"Project: {config['project']['name']}")
        print(f"Random seed: {seed}")
        print(f"Deterministic: {deterministic}")
        if initialize_only:
            print("Initialization successful.")
        print("=" * 50)
        targets = _run_preprocessing(config) if "preprocessing" in config else None
        if "analysis" in config or "figures" in config:
            import matplotlib

            matplotlib.use("Agg")
        trajectory = None
        if "analysis" in config:
            from src.analysis.pipeline import run_analysis

            paths = run_analysis(config, targets_path=targets)
            if "figures" in config:
                trajectory = paths.get("CryoSTAR")
                if trajectory is None:
                    raise ValueError("Full pipeline requires a verified CryoSTAR trajectory")
        if "figures" in config:
            from src.figures.pipeline import run_figures

            run_figures(config, trajectory_path=trajectory)
    except (OSError, ValueError, RuntimeError, FloatingPointError, AssertionError, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
