from abc import abstractmethod
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
import lightning as L
from lightning.pytorch import Callback
from torchmetrics import Metric


class _SemiSLTechnique(L.LightningModule):
    """Abstract base for semi-supervised learning methods.

    Captures the teacher-student + pseudo-label paradigm:
      1. Student (``self.model``) is trained with labeled supervision.
      2. EMA teacher (``self._ema_model``) generates pseudo-labels on weakly
         augmented unlabeled data.
      3. Student is trained for consistency against filtered pseudo-labels on
         strongly augmented unlabeled data.

    Mirrors the ``_SSLTechnique`` interface from Minerva 1.0, adapted for the
    two-stream (labeled + unlabeled) training protocol.

    Subclasses MUST implement:
      - ``forward``
      - ``_loss_step``
      - ``compute_labeled_loss``

    Optional overrides (sensible defaults provided):
      - ``validation_step``
      - ``configure_optimizers``
      - ``technique_callbacks``
      - ``technique_collate_fn``
      - ``recommended_transforms``
      - ``default_train_strategy``

    Provided free:
      - ``forward_teacher`` — EMA teacher forward (no grad)
      - ``_update_ema`` — warm-up EMA parameter/buffer update
      - ``_compute_metrics`` — torchmetrics logging helper

    Parameters
    ----------
    model : nn.Module
        The student network (full encoder + head, not just backbone).
    learning_rate : float
        Base learning rate for the default ``configure_optimizers``.
    ema_decay : float
        Maximum EMA decay coefficient. Actual decay follows a warm-up
        schedule: ``min(1 - 1/(step+1), ema_decay)``.
    conf_thresh : float
        Minimum pseudo-label confidence to include in the unlabeled loss.
    train_labeled_metrics : dict, optional
        ``{name: torchmetrics.Metric}`` computed on the labeled predictions
        each training step. Logged per epoch with ``sync_dist=True``.
    val_metrics : dict, optional
        ``{name: torchmetrics.Metric}`` computed on validation predictions
        (using the EMA teacher). Logged per epoch with ``sync_dist=True``.

    Notes
    -----
    DDP setup: use ``DDPStrategy(broadcast_buffers=False,
    find_unused_parameters=True)``. ``broadcast_buffers=False`` is
    required because each rank maintains its own EMA buffer state
    independently; broadcasting would overwrite the EMA updates.
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        ema_decay: float = 0.996,
        conf_thresh: float = 0.95,
        train_labeled_metrics: Optional[Dict[str, Metric]] = None,
        val_metrics: Optional[Dict[str, Metric]] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.ema_decay = ema_decay
        self.conf_thresh = conf_thresh
        self.metrics = {
            "train_labeled": train_labeled_metrics,
            "val": val_metrics,
        }
        self._ema_model: Optional[nn.Module] = None

    # ------------------------------------------------------------------ #
    # Abstract — subclasses MUST implement                                 #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def forward(self, x: Any, **kwargs) -> Any:
        """Student forward pass."""
        ...

    @abstractmethod
    def _loss_step(
        self,
        labeled_batch: Tuple[Tensor, Tensor],
        unlabeled_batch: Any,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]:
        """Compute the combined semi-supervised loss for one step.

        Parameters
        ----------
        labeled_batch : tuple (img, mask)
            Labeled pair from the labeled loader.
        unlabeled_batch : Any
            Unlabeled tuple. Structure is method-specific — for UniMatch V2:
            ``(img_w, img_s1, img_s2, ignore_mask, cutmix_box1, cutmix_box2)``.

        Returns
        -------
        total_loss : Tensor
            Combined loss — the backward target.
        labeled_loss : Tensor
            Supervised loss on the labeled batch.
        unlabeled_loss : Tensor
            Consistency loss on the unlabeled batch.
        pred_x : Tensor
            Student predictions on the labeled batch (for ``train_labeled_metrics``).
        target_x : Tensor
            Labeled ground truth (for ``train_labeled_metrics``).
        mask_ratio : float
            Fraction of unlabeled positions that passed the confidence filter.
        """
        ...

    @abstractmethod
    def compute_labeled_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        """Supervised loss used in both the labeled training phase and
        the default ``validation_step``."""
        ...

    # ------------------------------------------------------------------ #
    # Concrete — standard orchestration                                    #
    # ------------------------------------------------------------------ #

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        """Three-phase semi-supervised training step.

        Expects ``batch = {'labeled': labeled_batch, 'unlabeled': unlabeled_batch}``
        as produced by ``SemiSLDataModule.train_dataloader()``'s CombinedLoader.

        Logs (all with ``sync_dist=True``):
          - ``train_loss``           — total loss (on_step + on_epoch)
          - ``train_labeled_loss``   — supervised component (on_step + on_epoch)
          - ``train_unlabeled_loss`` — consistency component (on_step + on_epoch)
          - ``train_mask_ratio``     — fraction of confident pseudo-labels (on_step + on_epoch)
          - ``train_labeled_<name>`` — per-epoch metrics from ``train_labeled_metrics``
        """
        loss, labeled_loss, unlabeled_loss, pred_x, target_x, mask_ratio = (
            self._loss_step(batch["labeled"], batch["unlabeled"])
        )

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "train_labeled_loss",
            labeled_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train_unlabeled_loss",
            unlabeled_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train_mask_ratio", mask_ratio, on_step=True, on_epoch=True, sync_dist=True
        )

        for name, value in self._compute_metrics(
            pred_x, target_x, "train_labeled"
        ).items():
            self.log(
                name, value, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True
            )

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        """Default validation: EMA teacher forward + val_loss + val_metrics.

        Override for sliding-window inference, distributed mIoU accumulation,
        or when the validation batch format differs from ``(img, target, ...)``.
        """
        x, y = batch[0], batch[1]
        with torch.no_grad():
            pred = self._ema_model(x) if self._ema_model is not None else self.model(x)
        loss = self.compute_labeled_loss(pred, y)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        for name, value in self._compute_metrics(pred, y, "val").items():
            self.log(name, value, on_epoch=True, prog_bar=True, sync_dist=True)

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        """Update the EMA teacher after every optimizer step."""
        self._update_ema()

    # ------------------------------------------------------------------ #
    # EMA teacher — provided free                                          #
    # ------------------------------------------------------------------ #

    def setup(self, stage: str) -> None:
        """Initialize the EMA teacher as a frozen deepcopy of the student."""
        self._ema_model = deepcopy(self.model)
        self._ema_model.eval()
        for p in self._ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _update_ema(self) -> None:
        """Exponential moving average update for teacher parameters and buffers.

        Warm-up schedule: ``decay = min(1 - 1/(step+1), ema_decay)``.
        Both parameters and buffers (e.g., BatchNorm running statistics)
        are updated, matching the UniMatch V2 reference implementation.

        Note: ``_ema_model`` buffers are intentionally NOT synchronized
        across DDP ranks (requires ``broadcast_buffers=False`` in the
        DDP strategy). Each rank updates its own teacher independently.
        """
        assert self._ema_model is not None, "setup() must be called before training"
        decay = min(1.0 - 1.0 / (self.global_step + 1), self.ema_decay)
        for p_ema, p in zip(self._ema_model.parameters(), self.model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(self._ema_model.buffers(), self.model.buffers()):
            b_ema.copy_(b_ema * decay + b * (1.0 - decay))

    @torch.no_grad()
    def forward_teacher(self, x: Tensor, **kwargs) -> Tensor:
        """EMA teacher forward pass (no gradient, always in eval mode)."""
        assert self._ema_model is not None, "setup() must be called before training"
        return self._ema_model(x, **kwargs)

    # ------------------------------------------------------------------ #
    # Metrics helper                                                       #
    # ------------------------------------------------------------------ #

    def _compute_metrics(
        self, y_hat: Tensor, y: Tensor, stage: str
    ) -> Dict[str, Tensor]:
        """Compute torchmetrics for the given stage.

        Mirrors ``SimpleSupervisedModel._compute_metrics`` from Minerva.
        """
        if self.metrics[stage] is None:
            return {}
        return {
            f"{stage}_{name}": metric.to(self.device)(y_hat, y)
            for name, metric in self.metrics[stage].items()
        }

    # ------------------------------------------------------------------ #
    # Optional hooks — sensible defaults                                   #
    # ------------------------------------------------------------------ #

    def technique_callbacks(self) -> Optional[List[Callback]]:
        """Return a list of Lightning Callbacks specific to this technique."""
        return None

    def technique_collate_fn(self) -> Optional[Callable]:
        """Return a custom collate_fn for both dataloaders, or None."""
        return None

    def recommended_transforms(self) -> Optional[Any]:
        """Return recommended transforms (e.g., weak/strong pair), or None."""
        return None

    def default_train_strategy(self) -> str:
        """Lightning strategy string. DDP is standard for semi-supervised methods."""
        return "ddp"

    def configure_optimizers(self):
        """Default: Adam over ``self.model`` parameters only (teacher excluded).

        Override to add backbone/head param groups and polynomial LR decay,
        as in the UniMatch V2 reference.
        """
        return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
