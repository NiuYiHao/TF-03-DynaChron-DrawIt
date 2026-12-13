"""General utility functions for DynaChron."""

import os
import random

import numpy as np
import torch


DEFAULT_SEED = 42


def set_seed(
    seed: int = DEFAULT_SEED,
    deterministic: bool = True,
) -> None:
    """
    Set random seeds for reproducible experiments.

    Parameters
    ----------
    seed : int
        Global random seed.
    deterministic : bool
        Whether to enforce deterministic PyTorch operations.
    """

    # CUDA deterministic configuration
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)

    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic operations
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id: int) -> None:
    """Initialize random seeds for DataLoader workers."""

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int = DEFAULT_SEED) -> torch.Generator:
    """Create a reproducible PyTorch random generator."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator