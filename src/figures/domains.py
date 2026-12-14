"""Assign chain-specific, inclusive residue intervals in trajectory order."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


ResidueKey = tuple[str, int, str]
Region = tuple[str, int, int]


class Domains(NamedTuple):
    rrm1: NDArray[np.bool_]
    rrm2: NDArray[np.bool_]
    labels: NDArray[np.int_]


def domain_mask(keys: Sequence[ResidueKey], region: Region) -> NDArray[np.bool_]:
    """Include every insertion code at matching residue numbers on the selected chain."""
    chain, lo, hi = region
    if not isinstance(chain, str) or len(chain) > 1:
        raise ValueError(f"Invalid PDB chain: {chain!r}")
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (lo, hi)):
        raise ValueError(f"Expected integer residue bounds: {region}")
    if lo > hi:
        raise ValueError(f"Reversed residue interval: {region}")
    mask = np.array([c == chain and lo <= n <= hi for c, n, _ in keys], dtype=bool)
    if not mask.any():
        raise ValueError(f"No residues match chain and interval: {region}")
    return mask


def identify_domains(
    keys: Sequence[ResidueKey],
    rrm1: Region = ("X", 104, 176),
    rrm2: Region = ("X", 192, 262),
) -> Domains:
    """Return the two masks and palette indices (other=0, RRM1=1, RRM2=2)."""
    first = domain_mask(keys, rrm1)
    second = domain_mask(keys, rrm2)
    if (first & second).any():
        raise ValueError(f"RRM1 and RRM2 overlap on the trajectory: {rrm1}, {rrm2}")
    return Domains(first, second, first.astype(int) + 2 * second)


def backbone_edges(keys: Sequence[ResidueKey]) -> NDArray[np.int_]:
    """Return start indices i for continuous C-alpha links from i to i + 1."""
    edges = []
    for i, (left, right) in enumerate(zip(keys, keys[1:])):
        chain, number, code = left
        other, next_number, next_code = right
        if chain != other:
            continue
        # A run such as 10, 10A, 10B may continue to 11, but not directly to 11A.
        if next_number == number + 1 and next_code == "":
            edges.append(i)
        elif next_number == number:
            if not code and next_code == "A":
                edges.append(i)
            elif (len(code) == len(next_code) == 1 and code.isascii()
                  and code.isalnum() and next_code.isalnum() and ord(next_code) == ord(code) + 1):
                edges.append(i)
    return np.asarray(edges, dtype=int)
