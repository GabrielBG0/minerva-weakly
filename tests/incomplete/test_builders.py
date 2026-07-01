"""Smoke test for the full config -> datasets -> model -> datamodule ->
SimpleLightningPipeline.run(task='fit') chain, using tiny synthetic data."""

import numpy as np
import pytest
from PIL import Image

from minerva.pipelines.lightning_pipeline import SimpleLightningPipeline

from minerva_weakly.incomplete.builders import (
    build_datamodule,
    build_dpt,
    build_semi_datasets,
    build_trainer,
)
from minerva_weakly.incomplete.unimatch_v2 import UniMatchV2

NCLASS = 4
CROP = 56  # must be divisible by 14
IMG_SIZE = 64


def _write_image_pair(root, name):
    img = Image.fromarray(
        np.random.randint(0, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    )
    mask = Image.fromarray(
        np.random.randint(0, NCLASS, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    )
    img.save(root / f"{name}_img.png")
    mask.save(root / f"{name}_mask.png")
    return f"{name}_img.png {name}_mask.png"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    data_root = tmp_path / "data"
    data_root.mkdir()
    lines = [_write_image_pair(data_root, f"sample{i}") for i in range(2)]

    labeled_id_path = tmp_path / "labeled.txt"
    labeled_id_path.write_text("\n".join(lines) + "\n")

    unlabeled_id_path = tmp_path / "unlabeled.txt"
    unlabeled_id_path.write_text("\n".join(lines) + "\n")

    val_dir = tmp_path / "splits" / "pascal"
    val_dir.mkdir(parents=True)
    (val_dir / "val.txt").write_text("\n".join(lines) + "\n")

    return (
        {
            "dataset": "pascal",
            "data_root": str(data_root),
            "nclass": NCLASS,
            "crop_size": CROP,
            "epochs": 1,
            "batch_size": 1,
            "num_workers": 0,
            "lr": 1e-4,
            "lr_multi": 1.0,
            "conf_thresh": 0.0,
            "backbone": "dinov2_small",
            "lock_backbone": False,
        },
        str(labeled_id_path),
        str(unlabeled_id_path),
    )


def test_build_dpt(cfg):
    cfg_dict, _, _ = cfg
    model = build_dpt(cfg_dict)
    assert model.encoder_size == "small"


def test_build_semi_datasets(cfg):
    cfg_dict, labeled_id_path, unlabeled_id_path = cfg
    trainset_l, trainset_u, valset = build_semi_datasets(
        cfg_dict, labeled_id_path, unlabeled_id_path
    )
    assert len(trainset_l) == 2
    assert len(trainset_u) == 2
    assert len(valset) == 2


def test_end_to_end_fit(cfg, tmp_path):
    cfg_dict, labeled_id_path, unlabeled_id_path = cfg

    model = build_dpt(cfg_dict)
    trainset_l, trainset_u, valset = build_semi_datasets(
        cfg_dict, labeled_id_path, unlabeled_id_path
    )
    dm = build_datamodule(cfg_dict, trainset_l, trainset_u, valset)

    technique = UniMatchV2(
        model=model,
        nclass=NCLASS,
        learning_rate=cfg_dict["lr"],
        lr_multi=cfg_dict["lr_multi"],
        conf_thresh=cfg_dict["conf_thresh"],
        use_comp_drop=True,
        val_multiplier=14,
    )

    trainer = build_trainer(
        cfg_dict,
        str(tmp_path / "save"),
        strategy="auto",
        accelerator="cpu",
        devices=1,
        sync_batchnorm=False,
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )

    pipeline = SimpleLightningPipeline(
        model=technique, trainer=trainer, log_dir=str(tmp_path / "log")
    )
    pipeline.run(data=dm, task="fit")

    assert pipeline.run_status["status"] == "SUCCESS"
