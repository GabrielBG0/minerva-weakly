"""Smoke tests for UniMatchV2 — exercises the loss step and validation logic
using a tiny DPT(small) model and a generic nn.Module."""

import pytest
import torch
import torch.nn as nn

from minerva_weakly.models.semseg.dpt import DPT
from minerva_weakly.incomplete import UniMatchV2

NCLASS = 4
CROP = 56  # must be divisible by 14


@pytest.fixture(scope="module")
def model():
    return DPT(encoder_size="small", nclass=NCLASS)


@pytest.fixture(scope="module")
def technique(model):
    t = UniMatchV2(
        model, nclass=NCLASS, conf_thresh=0.0, use_comp_drop=True, val_multiplier=14
    )
    t.setup("fit")
    return t


class _SimpleSegModel(nn.Module):
    """Minimal segmentation model with no .backbone attribute."""

    def __init__(self, nclass: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, nclass, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.fixture(scope="module")
def generic_technique():
    m = _SimpleSegModel(nclass=NCLASS)
    t = UniMatchV2(m, nclass=NCLASS, conf_thresh=0.0)
    t.setup("fit")
    return t


def _fake_labeled(bs=2, c=CROP):
    img = torch.randn(bs, 3, c, c)
    mask = torch.randint(0, NCLASS, (bs, c, c))
    return img, mask


def _fake_unlabeled(bs=2, c=CROP):
    img_u_w = torch.randn(bs, 3, c, c)
    img_u_s1 = torch.randn(bs, 3, c, c)
    img_u_s2 = torch.randn(bs, 3, c, c)
    ignore_mask = torch.zeros(bs, c, c, dtype=torch.long)
    cutmix_box1 = torch.zeros(bs, c, c, dtype=torch.long)
    cutmix_box2 = torch.zeros(bs, c, c, dtype=torch.long)
    return img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2


def test_forward_returns_logits(technique):
    x = torch.randn(1, 3, CROP, CROP)
    out = technique.forward(x)
    assert out.shape == (1, NCLASS, CROP, CROP)


def test_forward_comp_drop(technique):
    x = torch.randn(4, 3, CROP, CROP)
    out = technique.forward(x, comp_drop=True)
    assert out.shape == (4, NCLASS, CROP, CROP)


def test_forward_teacher_shape(technique):
    x = torch.randn(2, 3, CROP, CROP)
    with torch.no_grad():
        out = technique.forward_teacher(x)
    assert out.shape == (2, NCLASS, CROP, CROP)


def test_loss_step_shapes_and_range(technique):
    lb = _fake_labeled()
    ub = _fake_unlabeled()
    total, loss_x, loss_u, pred_x, mask_x, mask_ratio = technique._loss_step(lb, ub)

    assert total.shape == ()
    assert loss_x.shape == ()
    assert loss_u.shape == ()
    assert pred_x.shape == (2, NCLASS, CROP, CROP)
    assert mask_x.shape == (2, CROP, CROP)
    assert 0.0 <= mask_ratio <= 1.0


def test_loss_step_loss_finite(technique):
    lb = _fake_labeled()
    ub = _fake_unlabeled()
    total, loss_x, loss_u, *_ = technique._loss_step(lb, ub)
    assert torch.isfinite(total)
    assert torch.isfinite(loss_x)
    assert torch.isfinite(loss_u)


def test_compute_labeled_loss(technique):
    pred = torch.randn(2, NCLASS, CROP, CROP)
    target = torch.randint(0, NCLASS, (2, CROP, CROP))
    loss = technique.compute_labeled_loss(pred, target)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_validation_step_accumulates_metric(technique):
    # validation_step should update _miou_metric without error
    img = torch.randn(1, 3, CROP, CROP)
    mask = torch.randint(0, NCLASS, (1, CROP, CROP))
    batch = (img, mask, "dummy_id")
    technique.validation_step(batch, 0)
    # metric should have accumulated at least one sample
    miou = technique._miou_metric.compute()
    assert 0.0 <= float(miou) <= 1.0
    technique._miou_metric.reset()


def test_dpt_configs_complete():
    for size in ("small", "base", "large", "giant"):
        m = DPT(encoder_size=size, nclass=2)
        assert m.encoder_size == size


class TestUniMatchV2Generic:
    """Verify UniMatchV2 works with a plain nn.Module (no .backbone, no comp_drop)."""

    def test_forward_no_comp_drop_kwarg(self, generic_technique):
        x = torch.randn(1, 3, CROP, CROP)
        out = generic_technique.forward(x)
        assert out.shape == (1, NCLASS, CROP, CROP)

    def test_loss_step_finite(self, generic_technique):
        lb = _fake_labeled()
        ub = _fake_unlabeled()
        total, loss_x, loss_u, pred_x, mask_x, mask_ratio = (
            generic_technique._loss_step(lb, ub)
        )
        assert torch.isfinite(total)
        assert torch.isfinite(loss_x)
        assert torch.isfinite(loss_u)
        assert pred_x.shape == (2, NCLASS, CROP, CROP)
        assert 0.0 <= mask_ratio <= 1.0

    def test_configure_optimizers_single_param_group(self, generic_technique):
        # Trainer is not available in unit tests, so patch estimated_stepping_batches
        class _FakeTrainer:
            estimated_stepping_batches = 100

        generic_technique.trainer = _FakeTrainer()
        result = generic_technique.configure_optimizers()
        optimizer = result["optimizer"]
        assert len(optimizer.param_groups) == 1
