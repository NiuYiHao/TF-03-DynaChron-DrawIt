# Copyright 2023 Bytedance Inc.
# SPDX-License-Identifier: Apache-2.0
# DynaChron: regrouped the embedded definitions and made imports explicit.
# See source.py for attribution, upstream paths and the full license.
"""CryoSTAR coordinate deformation and shape checks."""
from abc import ABC, abstractmethod

import torch


# cryostar/utils/misc.py
def CHECK_SHAPE(tensor, expected_shape):
    if len(tensor.shape) != len(expected_shape):
        return False
    for a, b in zip(tuple(tensor.shape), tuple(expected_shape)):
        if b is not None and a != b:
            return False
    return True


def ASSERT_SHAPE(tensor, expected_shape):
    assert CHECK_SHAPE(tensor, expected_shape), f"Expected shape {expected_shape}, got {tensor.shape}"


# cryostar/gmm/deformer.py
class DeformerProtocol(ABC):

    @abstractmethod
    def transform(self, deformation, coords):
        """
        Input:
            deformation: (bsz, _)
            coords: (num_coords, 3)

        Returns:
            (bsz, num_coords, 3)
        """


class E3Deformer(torch.nn.Module, DeformerProtocol):

    def transform(self, deformation, coords):
        ASSERT_SHAPE(coords, (None, 3))
        ASSERT_SHAPE(deformation, (None, coords.shape[0] * 3))

        bsz = deformation.shape[0]
        shift = deformation.reshape(bsz, -1, 3)
        return shift + coords
