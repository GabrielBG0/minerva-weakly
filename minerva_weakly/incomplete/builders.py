"""Config-driven builders wiring UniMatch V2 components together.

Mirrors the construction logic inlined in UniMatch-V2's ``unimatch_v2.py``
(model_configs dict, pretrained backbone loading, split-file dataset
construction, required DDP flags) but produces plain objects — ``DPT``,
``SemiDataset``, ``SemiSLDataModule``, ``L.Trainer`` — that compose with
Minerva's ``SimpleLightningPipeline`` instead of a hand-rolled training loop.

Expected ``cfg`` keys (matches UniMatch-V2's ``configs/<dataset>.yaml``):
``dataset``, ``data_root``, ``nclass``, ``crop_size``, ``epochs``,
``batch_size``, ``backbone`` (e.g. ``'dinov2_small'``), ``lock_backbone``,
plus the optional ``pretrained_backbone_path`` (UniMatch-V2 hardcodes this
as ``./pretrained/{backbone}.pth``; here it must be passed explicitly).
"""

from typing import Any, Dict, Optional, Tuple

import lightning as L
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import Dataset

from minerva_weakly.data.semi_dataset import SemiDataset
from minerva_weakly.incomplete.data_module import SemiSLDataModule
from minerva_weakly.models.semseg.dpt import DPT


def build_dpt(cfg: Dict[str, Any]) -> DPT:
    """Build a DPT model from a UniMatch-V2-style config dict.

    ``cfg['backbone']`` is expected as ``'dinov2_<size>'`` (e.g.
    ``'dinov2_small'``); only the size suffix is used since ``DPT`` resolves
    ``features``/``out_channels`` itself via ``DPT_CONFIGS``.
    """
    encoder_size = cfg["backbone"].split("_")[-1]
    return DPT(
        encoder_size=encoder_size,
        nclass=cfg["nclass"],
        pretrained_backbone=cfg.get("pretrained_backbone_path"),
        lock_backbone=cfg.get("lock_backbone", False),
    )


def build_semi_datasets(
    cfg: Dict[str, Any], labeled_id_path: str, unlabeled_id_path: str
) -> Tuple[Dataset, Dataset, Dataset]:
    """Build ``(trainset_l, trainset_u, valset)`` from split files.

    ``trainset_l`` is built without ``nsample`` upsampling — pair this with
    ``SemiSLDataModule(upsample_labeled=True)`` (the default), which already
    replicates the labeled dataset to match the unlabeled one. Passing
    ``nsample`` here too would silently double-replicate.
    """
    trainset_u = SemiDataset(
        cfg["dataset"], cfg["data_root"], "train_u", cfg["crop_size"], unlabeled_id_path
    )
    trainset_l = SemiDataset(
        cfg["dataset"], cfg["data_root"], "train_l", cfg["crop_size"], labeled_id_path
    )
    valset = SemiDataset(cfg["dataset"], cfg["data_root"], "val")
    return trainset_l, trainset_u, valset


def build_datamodule(
    cfg: Dict[str, Any],
    labeled_dataset: Dataset,
    unlabeled_dataset: Dataset,
    val_dataset: Optional[Dataset] = None,
) -> SemiSLDataModule:
    """Wrap datasets in a ``SemiSLDataModule`` using ``batch_size``/``num_workers`` from cfg."""
    return SemiSLDataModule(
        labeled_dataset=labeled_dataset,
        unlabeled_dataset=unlabeled_dataset,
        val_dataset=val_dataset,
        labeled_batch_size=cfg.get("batch_size", 1),
        unlabeled_batch_size=cfg.get("batch_size", 1),
        num_workers=cfg.get("num_workers", 4),
        drop_last=True,
    )


def build_trainer(cfg: Dict[str, Any], save_path: str, **trainer_kwargs) -> L.Trainer:
    """Build a ``Trainer`` with the DDP flags required by comp_drop + per-rank EMA.

    ``broadcast_buffers=False`` is required because each DDP rank maintains its
    own EMA teacher buffer state independently; broadcasting would overwrite
    the EMA updates. ``find_unused_parameters=True`` is required because
    Complementary Dropout skips some channels per forward pass. Pass
    ``strategy=...``/``accelerator=...`` in ``trainer_kwargs`` to override
    (e.g. for single-device tests).
    """
    defaults: Dict[str, Any] = dict(
        max_epochs=cfg["epochs"],
        default_root_dir=save_path,
        strategy=DDPStrategy(broadcast_buffers=False, find_unused_parameters=True),
        sync_batchnorm=True,
    )
    defaults.update(trainer_kwargs)
    return L.Trainer(**defaults)
