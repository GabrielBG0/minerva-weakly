"""CLI entrypoint for training UniMatch V2 via Minerva's ``SimpleLightningPipeline``.

Usage
-----
python -m minerva_weakly.incomplete.train \\
    --config-path configs/pascal.yaml \\
    --labeled-id-path splits/pascal/92/labeled.txt \\
    --unlabeled-id-path splits/pascal/92/unlabeled.txt \\
    --save-path exp/pascal/unimatch_v2/92 \\
    --pretrained-backbone-path pretrained/dinov2_small.pth

``config-path`` follows UniMatch-V2's ``configs/<dataset>.yaml`` schema
(``dataset``, ``data_root``, ``nclass``, ``crop_size``, ``epochs``,
``batch_size``, ``lr``, ``lr_multi``, ``conf_thresh``, ``backbone``,
``lock_backbone``) and is usable as-is; only ``pretrained_backbone_path`` is
new, since UniMatch-V2 hardcodes that path instead of taking it as a field.
"""

import argparse
from typing import Any, Dict, Optional, Tuple

import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from minerva.pipelines.lightning_pipeline import SimpleLightningPipeline

from minerva_weakly.incomplete.builders import (
    build_datamodule,
    build_dpt,
    build_semi_datasets,
    build_trainer,
)
from minerva_weakly.incomplete.data_module import SemiSLDataModule
from minerva_weakly.incomplete.unimatch_v2 import UniMatchV2


def build_pipeline(
    cfg: Dict[str, Any],
    labeled_id_path: str,
    unlabeled_id_path: str,
    save_path: str,
    pretrained_backbone_path: Optional[str] = None,
    seed: int = 0,
) -> Tuple[SimpleLightningPipeline, SemiSLDataModule]:
    """Wire config + split files into a ``(SimpleLightningPipeline, SemiSLDataModule)`` pair."""
    if pretrained_backbone_path is not None:
        cfg = {**cfg, "pretrained_backbone_path": pretrained_backbone_path}

    model = build_dpt(cfg)
    trainset_l, trainset_u, valset = build_semi_datasets(
        cfg, labeled_id_path, unlabeled_id_path
    )
    dm = build_datamodule(cfg, trainset_l, trainset_u, valset)

    technique = UniMatchV2(
        model=model,
        nclass=cfg["nclass"],
        learning_rate=cfg["lr"],
        lr_multi=cfg["lr_multi"],
        conf_thresh=cfg["conf_thresh"],
        use_comp_drop=True,
        val_multiplier=14,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=save_path,
        filename="best",
        monitor="val_mIoU",
        mode="max",
        save_last=True,
    )
    trainer = build_trainer(cfg, save_path, callbacks=[checkpoint_callback])

    pipeline = SimpleLightningPipeline(
        model=technique, trainer=trainer, log_dir=save_path, seed=seed
    )
    return pipeline, dm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train UniMatch V2 via minerva-weakly's SimpleLightningPipeline"
    )
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--labeled-id-path", required=True)
    parser.add_argument("--unlabeled-id-path", required=True)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--pretrained-backbone-path", default=None)
    parser.add_argument("--ckpt-path", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config_path, "r") as f:
        cfg = yaml.safe_load(f)

    pipeline, dm = build_pipeline(
        cfg,
        args.labeled_id_path,
        args.unlabeled_id_path,
        args.save_path,
        pretrained_backbone_path=args.pretrained_backbone_path,
        seed=args.seed,
    )
    pipeline.run(data=dm, task="fit", ckpt_path=args.ckpt_path)


if __name__ == "__main__":
    main()
