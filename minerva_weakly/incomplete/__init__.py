"""Incomplete supervision — semi-supervised learning methods.

Methods for when only a subset of training data has ground-truth labels.
"""

from .base import _SemiSLTechnique
from .data_module import SemiSLDataModule

__all__ = ["_SemiSLTechnique", "SemiSLDataModule"]
