"""Residue membership checks for the two domains in notebook 03."""

import numpy as np
import pytest

from src.figures.domains import backbone_edges, domain_mask, identify_domains


def test_np5_inclusive_endpoints_and_insertions():
    keys = [("X", n, "") for n in (103, 104, 176, 177, 191, 192, 262, 263)]
    keys += [("Y", 104, ""), ("X", 176, "A"), ("X", 192, "B")]
    first, second, labels = identify_domains(keys)
    assert first.dtype == second.dtype == np.bool_
    np.testing.assert_array_equal(labels, [0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 2])
    np.testing.assert_array_equal(first, labels == 1)
    np.testing.assert_array_equal(second, labels == 2)


def test_configurable_chains_preserve_input_order():
    keys = [("B", 4, ""), ("A", 4, ""), ("B", 5, "")]
    result = identify_domains(keys, rrm1=("A", 4, 4), rrm2=("B", 4, 4))
    np.testing.assert_array_equal(result.labels, [2, 1, 0])


@pytest.mark.parametrize("region", [
    ("Y", 104, 176), ("X", 105, 175), ("X", 176, 104),
    ("XX", 104, 176), ("X", True, 176), ("X", 104, 176.5),
])
def test_invalid_or_unmatched_region(region):
    with pytest.raises(ValueError):
        domain_mask([("X", 104, ""), ("X", 176, "")], region)


def test_empty_second_domain():
    with pytest.raises(ValueError, match="No residues"):
        identify_domains([("X", 104, "")])


def test_shared_endpoint_is_an_overlap():
    with pytest.raises(ValueError, match="overlap"):
        identify_domains([("X", 176, "A")], rrm2=("X", 176, 262))


@pytest.mark.parametrize(("keys", "expected"), [
    ([], []),
    ([("X", 1, "")], []),
    ([("X", 1, ""), ("X", 2, ""), ("X", 4, ""), ("X", 5, "")], [0, 2]),
    ([("X", 1, ""), ("Y", 2, ""), ("Y", 3, "")], [1]),
    ([("X", 1, ""), ("Y", 1, "A")], []),
    ([("X", 10, ""), ("X", 10, "A"), ("X", 10, "B"), ("X", 11, "")], [0, 1, 2]),
    ([("X", 10, ""), ("X", 10, "B"), ("X", 10, "D"), ("X", 11, "A")], []),
    ([("X", 10, "Z"), ("X", 10, "[")], []),
    ([("X", 10, "@"), ("X", 10, "A")], []),
    ([("X", 10, "B"), ("X", 10, "A"), ("X", 9, "")], []),
])
def test_backbone_edges(keys, expected):
    edges = backbone_edges(keys)
    assert edges.dtype == np.dtype(int)
    np.testing.assert_array_equal(edges, expected)
