"""Incomplete supervision — semi-supervised learning methods.

Methods for when only a subset of training data has ground-truth labels.
"""

from .base import _SemiSLTechnique
from .data_module import SemiSLDataModule
from .unimatch_v2 import UniMatchV2

__all__ = ["_SemiSLTechnique", "SemiSLDataModule", "UniMatchV2"]
