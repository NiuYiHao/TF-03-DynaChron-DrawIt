"""Main entry point for DynaChron."""

import argparse
from pathlib import Path

import yaml

from src.utils import set_seed


def main():
    parser = argparse.ArgumentParser(
        description="DynaChron experiment runner"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )

    args = parser.parse_args()

    # Load configuration
    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Initialize random seeds
    seed = config["experiment"]["seed"]
    deterministic = config["experiment"]["deterministic"]

    set_seed(
        seed=seed,
        deterministic=deterministic,
    )

    print("=" * 50)
    print(f"Project: {config['project']['name']}")
    print(f"Random seed: {seed}")
    print(f"Deterministic: {deterministic}")
    print("Initialization successful.")
    print("=" * 50)


if __name__ == "__main__":
    main()