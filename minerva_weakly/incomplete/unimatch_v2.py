from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torchmetrics.classification import MulticlassJaccardIndex

from minerva_weakly.incomplete.base import _SemiSLTechnique


class UniMatchV2(_SemiSLTechnique):
    """UniMatch V2 — semi-supervised semantic segmentation via teacher-student.

    Implements the three-phase training loop from:
        "UniMatch V2: Pushing the Limit of Semi-Supervised Semantic Segmentation"
        Yang et al., TPAMI 2025

    The student processes two strongly-augmented views of each unlabeled image;
    the EMA teacher provides pseudo-labels from the weakly-augmented view.
    CutMix augmentation is applied in-batch during training.

    Expected batch format (from ``SemiSLDataModule`` + ``SemiDataset``):

    .. code-block:: python

        labeled_batch   = (img_x, mask_x)
        unlabeled_batch = (img_u_w, img_u_s1, img_u_s2,
                           ignore_mask, cutmix_box1, cutmix_box2)

    Parameters
    ----------
    model : nn.Module
        Student model. The EMA teacher is built as a frozen deepcopy inside
        ``_SemiSLTechnique.setup()``. If the model exposes a ``.backbone``
        attribute, ``configure_optimizers`` will create separate param groups
        for backbone and head; otherwise all parameters share one group.
    nclass : int
        Number of segmentation classes.
    learning_rate : float
        Base LR. Default ``1e-4``.
    lr_multi : float
        LR multiplier for the head param group (only used when the model has a
        ``.backbone`` attribute). Head LR = ``learning_rate * lr_multi``.
        Default ``40.0``.
    ema_decay : float
        Maximum EMA decay. Warm-up schedule: ``min(1-1/(step+1), ema_decay)``.
    conf_thresh : float
        Minimum softmax confidence for a pseudo-label to count toward the
        unlabeled loss. Default ``0.95``.
    ignore_index : int
        Label value to ignore in loss and metrics. Default ``255``.
    val_multiplier : int
        During validation, images are resized to the nearest multiple of this
        value before inference and scaled back after. Set to ``14`` for
        DINOv2-based models (patch size). Default ``1`` (no resize).
    use_comp_drop : bool
        If ``True``, passes ``comp_drop=True/False`` to the model's forward
        during the strong-view phase (Complementary Dropout). Requires the
        model to accept a ``comp_drop`` keyword argument (e.g. DPT).
        Default ``False``.

    Notes
    -----
    DDP setup: use ``DDPStrategy(broadcast_buffers=False,
    find_unused_parameters=True, sync_batchnorm=True)``.

    For DPT/DINOv2 models use ``use_comp_drop=True, val_multiplier=14``.
    """

    def __init__(
        self,
        model: nn.Module,
        nclass: int,
        learning_rate: float = 1e-4,
        lr_multi: float = 40.0,
        ema_decay: float = 0.996,
        conf_thresh: float = 0.95,
        ignore_index: int = 255,
        val_multiplier: int = 1,
        use_comp_drop: bool = False,
    ) -> None:
        super().__init__(
            model=model,
            learning_rate=learning_rate,
            ema_decay=ema_decay,
            conf_thresh=conf_thresh,
        )
        self.nclass = nclass
        self.lr_multi = lr_multi
        self.ignore_index = ignore_index
        self.val_multiplier = val_multiplier
        self.use_comp_drop = use_comp_drop

        self._criterion_l = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self._criterion_u = nn.CrossEntropyLoss(reduction="none")

        # Epoch-level mIoU metric — handles DDP reduction automatically
        self._miou_metric = MulticlassJaccardIndex(
            num_classes=nclass,
            ignore_index=ignore_index,
            average="macro",
        )

    # ------------------------------------------------------------------ #
    # Abstract implementations                                             #
    # ------------------------------------------------------------------ #

    def forward(self, x: Tensor, comp_drop: bool = False) -> Tensor:
        if self.use_comp_drop:
            return self.model(x, comp_drop=comp_drop)
        return self.model(x)

    def compute_labeled_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return self._criterion_l(pred, target)

    def _loss_step(
        self,
        labeled_batch: Tuple[Tensor, Tensor],
        unlabeled_batch: Any,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]:
        """Three-phase semi-supervised loss.

        Phase 1 — supervised loss on labeled data.
        Phase 2 — EMA teacher generates pseudo-labels on the weak unlabeled view.
        Phase 3 — student consistency loss on two CutMix-augmented strong views
                   with Complementary Dropout; pseudo-labels filtered by conf_thresh.
        """
        img_x, mask_x = labeled_batch
        img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2 = (
            unlabeled_batch
        )

        # ---- Phase 1: supervised ---------------------------------------- #
        pred_x = self.forward(img_x)
        loss_x = self.compute_labeled_loss(pred_x, mask_x)

        # ---- Phase 2: pseudo-labels from EMA teacher -------------------- #
        with torch.no_grad():
            pred_u_w = self.forward_teacher(img_u_w)
            conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
            mask_u_w = pred_u_w.argmax(dim=1)

        # ---- Apply CutMix to strong views and pseudo-labels ------------- #
        box1_img = cutmix_box1.unsqueeze(1).expand_as(img_u_s1)
        box2_img = cutmix_box2.unsqueeze(1).expand_as(img_u_s2)

        img_u_s1 = img_u_s1.clone()
        img_u_s2 = img_u_s2.clone()
        img_u_s1[box1_img == 1] = img_u_s1.flip(0)[box1_img == 1]
        img_u_s2[box2_img == 1] = img_u_s2.flip(0)[box2_img == 1]

        mask_u_w_cm1 = mask_u_w.clone()
        conf_u_w_cm1 = conf_u_w.clone()
        ignore_mask_cm1 = ignore_mask.clone()
        mask_u_w_cm1[cutmix_box1 == 1] = mask_u_w.flip(0)[cutmix_box1 == 1]
        conf_u_w_cm1[cutmix_box1 == 1] = conf_u_w.flip(0)[cutmix_box1 == 1]
        ignore_mask_cm1[cutmix_box1 == 1] = ignore_mask.flip(0)[cutmix_box1 == 1]

        mask_u_w_cm2 = mask_u_w.clone()
        conf_u_w_cm2 = conf_u_w.clone()
        ignore_mask_cm2 = ignore_mask.clone()
        mask_u_w_cm2[cutmix_box2 == 1] = mask_u_w.flip(0)[cutmix_box2 == 1]
        conf_u_w_cm2[cutmix_box2 == 1] = conf_u_w.flip(0)[cutmix_box2 == 1]
        ignore_mask_cm2[cutmix_box2 == 1] = ignore_mask.flip(0)[cutmix_box2 == 1]

        # ---- Phase 3: student with Complementary Dropout ---------------- #
        pred_u_s1, pred_u_s2 = self.forward(
            torch.cat([img_u_s1, img_u_s2]), comp_drop=True
        ).chunk(2)

        # Confidence-filtered unlabeled losses
        valid1 = (conf_u_w_cm1 >= self.conf_thresh) & (
            ignore_mask_cm1 != self.ignore_index
        )
        loss_u_s1 = self._criterion_u(pred_u_s1, mask_u_w_cm1)
        loss_u_s1 = (loss_u_s1 * valid1).sum() / (
            ignore_mask_cm1 != self.ignore_index
        ).sum().clamp(min=1)

        valid2 = (conf_u_w_cm2 >= self.conf_thresh) & (
            ignore_mask_cm2 != self.ignore_index
        )
        loss_u_s2 = self._criterion_u(pred_u_s2, mask_u_w_cm2)
        loss_u_s2 = (loss_u_s2 * valid2).sum() / (
            ignore_mask_cm2 != self.ignore_index
        ).sum().clamp(min=1)

        loss_u = (loss_u_s1 + loss_u_s2) / 2.0
        loss = (loss_x + loss_u) / 2.0

        # mask_ratio: fraction of confident non-ignored unlabeled pixels
        valid_total = (ignore_mask != self.ignore_index).sum().clamp(min=1)
        mask_ratio = float(
            ((conf_u_w >= self.conf_thresh) & (ignore_mask != self.ignore_index))
            .sum()
            .item()
            / valid_total.item()
        )

        return loss, loss_x, loss_u, pred_x, mask_x, mask_ratio

    # ------------------------------------------------------------------ #
    # Validation — overrides the default in _SemiSLTechnique             #
    # ------------------------------------------------------------------ #

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        """Compute mIoU via EMA teacher on the validation split.

        The val batch from ``SemiDataset`` is ``(img, mask, id)``.
        Images are resized to the nearest multiple of ``val_multiplier``
        (DINOv2 patch size = 14) before inference, then the prediction is
        upsampled back to the original resolution.
        """
        img, mask = batch[0], batch[1]
        ori_h, ori_w = img.shape[-2:]

        # Resize to nearest multiple of val_multiplier
        m = self.val_multiplier
        new_h = int(ori_h / m + 0.5) * m
        new_w = int(ori_w / m + 0.5) * m
        if new_h != ori_h or new_w != ori_w:
            img = F.interpolate(
                img, (new_h, new_w), mode="bilinear", align_corners=True
            )

        pred = self.forward_teacher(img)

        if new_h != ori_h or new_w != ori_w:
            pred = F.interpolate(
                pred, (ori_h, ori_w), mode="bilinear", align_corners=True
            )

        loss = self.compute_labeled_loss(pred, mask.long())
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)

        pred_class = pred.argmax(dim=1)
        self._miou_metric.to(self.device).update(pred_class, mask.long())

    def on_validation_epoch_end(self) -> None:
        miou = self._miou_metric.compute()
        self.log("val_mIoU", miou * 100.0, on_epoch=True, prog_bar=True, sync_dist=True)
        self._miou_metric.reset()

    # ------------------------------------------------------------------ #
    # Optimizers & LR schedule                                            #
    # ------------------------------------------------------------------ #

    def configure_optimizers(self):
        """AdamW with two param groups and polynomial LR decay.

        - Backbone group:  ``learning_rate``
        - Head group:      ``learning_rate * lr_multi``

        The polynomial scheduler ``lr * (1 - step / total_steps)^0.9`` is
        applied per step, matching the original UniMatch V2 implementation.
        """
        if hasattr(self.model, "backbone"):
            backbone_params = [
                p for p in self.model.backbone.parameters() if p.requires_grad
            ]
            head_params = [
                p for name, p in self.model.named_parameters() if "backbone" not in name
            ]
            param_groups = [
                {"params": backbone_params, "lr": self.learning_rate},
                {"params": head_params, "lr": self.learning_rate * self.lr_multi},
            ]
        else:
            param_groups = [
                {"params": list(self.model.parameters()), "lr": self.learning_rate}
            ]

        optimizer = AdamW(
            param_groups,
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )

        # Poly LR — needs total steps, available once the Trainer is attached
        total_steps = self.trainer.estimated_stepping_batches

        def poly_lr(step: int) -> float:
            return max(0.0, (1.0 - step / total_steps) ** 0.9)

        scheduler = LambdaLR(optimizer, lr_lambda=poly_lr)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    # ------------------------------------------------------------------ #
    # Optional hints                                                       #
    # ------------------------------------------------------------------ #

    def default_train_strategy(self) -> str:
        return "ddp"
