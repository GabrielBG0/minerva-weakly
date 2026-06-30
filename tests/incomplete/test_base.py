"""Tests for _SemiSLTechnique and SemiSLDataModule."""

from copy import deepcopy
from typing import Any, Tuple

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import TensorDataset

from weakly_minerva.incomplete import SemiSLDataModule, _SemiSLTechnique


# ---------------------------------------------------------------------------
# Minimal concrete implementation for testing
# ---------------------------------------------------------------------------

class _DummyModel(nn.Module):
    def __init__(self, n_classes: int = 4):
        super().__init__()
        self.fc = nn.Linear(8, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x)


class _DummySemiSL(_SemiSLTechnique):
    """Minimal concrete subclass — supervised CE + trivial pseudo-label loss."""

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return self.model(x)

    def compute_labeled_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return nn.functional.cross_entropy(pred, target)

    def _loss_step(
        self,
        labeled_batch: Tuple[Tensor, Tensor],
        unlabeled_batch: Any,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]:
        img_x, mask_x = labeled_batch
        img_w = unlabeled_batch[0]

        # Labeled loss
        pred_x = self.forward(img_x)
        labeled_loss = self.compute_labeled_loss(pred_x, mask_x)

        # Teacher pseudo-labels
        with torch.no_grad():
            teacher_pred = self.forward_teacher(img_w)
            conf = teacher_pred.softmax(dim=-1).max(dim=-1)[0]
            pseudo = teacher_pred.argmax(dim=-1)

        # Unlabeled consistency loss
        pred_u = self.forward(img_w)
        unlabeled_loss = nn.functional.cross_entropy(pred_u, pseudo)
        mask_ratio = float((conf >= self.conf_thresh).float().mean().item())

        total_loss = (labeled_loss + unlabeled_loss) / 2.0
        return total_loss, labeled_loss, unlabeled_loss, pred_x, mask_x, mask_ratio


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model():
    return _DummyModel(n_classes=4)


@pytest.fixture
def technique(model):
    t = _DummySemiSL(model, learning_rate=1e-3, ema_decay=0.996, conf_thresh=0.5)
    t.setup("fit")
    return t


@pytest.fixture
def labeled_dataset():
    x = torch.randn(20, 8)
    y = torch.randint(0, 4, (20,))
    return TensorDataset(x, y)


@pytest.fixture
def unlabeled_dataset():
    # Unlabeled batch: (img_w,)  — minimal format
    x = torch.randn(40, 8)
    return TensorDataset(x)


# ---------------------------------------------------------------------------
# _SemiSLTechnique tests
# ---------------------------------------------------------------------------

def test_ema_initialized(technique):
    assert technique._ema_model is not None


def test_ema_frozen(technique):
    for p in technique._ema_model.parameters():
        assert not p.requires_grad


def test_ema_starts_as_copy(technique):
    for p, p_ema in zip(
        technique.model.parameters(), technique._ema_model.parameters()
    ):
        assert torch.allclose(p.data, p_ema.data)


def test_ema_update_shifts_toward_student(technique):
    # Modify student params with a large random delta
    with torch.no_grad():
        for p in technique.model.parameters():
            p.add_(torch.randn_like(p) * 10.0)

    teacher_before = deepcopy(
        list(technique._ema_model.parameters())[0].data.clone()
    )
    technique._update_ema()
    teacher_after = list(technique._ema_model.parameters())[0].data.clone()
    student_param = list(technique.model.parameters())[0].data.clone()

    # Teacher should have moved toward student
    dist_before = (teacher_before - student_param).norm()
    dist_after = (teacher_after - student_param).norm()
    assert dist_after < dist_before


def test_forward_teacher_no_grad(technique):
    x = torch.randn(2, 8)
    out = technique.forward_teacher(x)
    assert out.shape == (2, 4)
    # EMA model should not create a grad_fn
    assert out.grad_fn is None


def test_default_val_strategy(technique):
    assert technique.default_train_strategy() == "ddp"


def test_technique_hooks_return_none(technique):
    assert technique.technique_callbacks() is None
    assert technique.technique_collate_fn() is None
    assert technique.recommended_transforms() is None


# ---------------------------------------------------------------------------
# SemiSLDataModule tests
# ---------------------------------------------------------------------------

def test_datamodule_batch_format(labeled_dataset, unlabeled_dataset):
    dm = SemiSLDataModule(
        labeled_dataset=labeled_dataset,
        unlabeled_dataset=unlabeled_dataset,
        labeled_batch_size=4,
        unlabeled_batch_size=4,
        num_workers=0,
        pin_memory=False,
    )
    loader = dm.train_dataloader()
    # CombinedLoader iteration outside a Trainer yields (batch_dict, batch_idx, dataloader_idx)
    raw = next(iter(loader))
    batch = raw[0] if isinstance(raw, tuple) else raw
    assert "labeled" in batch
    assert "unlabeled" in batch


def test_datamodule_upsample(labeled_dataset, unlabeled_dataset):
    dm = SemiSLDataModule(
        labeled_dataset=labeled_dataset,
        unlabeled_dataset=unlabeled_dataset,
        upsample_labeled=True,
        num_workers=0,
        pin_memory=False,
    )
    assert len(dm._labeled_dataset) == len(unlabeled_dataset)


def test_datamodule_no_upsample(labeled_dataset, unlabeled_dataset):
    dm = SemiSLDataModule(
        labeled_dataset=labeled_dataset,
        unlabeled_dataset=unlabeled_dataset,
        upsample_labeled=False,
        num_workers=0,
        pin_memory=False,
    )
    assert len(dm._labeled_dataset) == len(labeled_dataset)


# ---------------------------------------------------------------------------
# End-to-end _loss_step
# ---------------------------------------------------------------------------

def test_loss_step_returns_valid_values(technique):
    labeled_batch = (torch.randn(2, 8), torch.randint(0, 4, (2,)))
    unlabeled_batch = (torch.randn(2, 8),)

    total, l_loss, u_loss, pred_x, tgt_x, mask_ratio = technique._loss_step(
        labeled_batch, unlabeled_batch
    )

    assert total.shape == ()
    assert l_loss.shape == ()
    assert u_loss.shape == ()
    assert 0.0 <= mask_ratio <= 1.0
    assert pred_x.shape == (2, 4)
    assert tgt_x.shape == (2,)
