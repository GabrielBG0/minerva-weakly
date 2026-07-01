# minerva-weakly

A weakly supervised learning complement to the [Minerva](https://github.com/discovery-unicamp/Minerva) library. Sibling to [`minerva-opt`](https://github.com/discovery-unicamp/minerva-opt) (hyperparameter optimization and ablation studies).

Minerva 1.0 adds `_SSLTechnique` for **self-supervised** learning. This library covers the other side: **weakly supervised** learning, where labels exist but are incomplete, coarse, or noisy.

---

## Taxonomy

Based on the weak supervision taxonomy from Zhou (2018):

| Branch            | Problem                                                                   | Status      |
| ----------------- | ------------------------------------------------------------------------- | ----------- |
| **`incomplete/`** | Only a subset of training data has labels                                 | Implemented |
| **`inexact/`**    | Labels are coarser than the target task (e.g., image-level → pixel-level) | Planned     |
| **`inaccurate/`** | Some labels are incorrect (noisy labels, crowdsourcing)                   | Planned     |

---

## Installation

```bash
pip install -e .
```

Or with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

**Dependencies:** `torch>=2.0`, `lightning>=2.0`, `torchmetrics>=1.0`, `minerva`

---

## Incomplete Supervision (Semi-Supervised Learning)

The `incomplete/` branch implements the teacher-student + pseudo-label paradigm:

1. The **student** is trained on labeled data with standard supervision.
2. The **EMA teacher** generates pseudo-labels on weakly-augmented unlabeled images.
3. The student trains for consistency against confidence-filtered pseudo-labels on strongly-augmented unlabeled images.

### Core Abstractions

#### `_SemiSLTechnique`

Abstract `LightningModule` base class. Mirrors the `_SSLTechnique` interface from Minerva 1.0.

```python
from minerva_weakly.incomplete import _SemiSLTechnique

class MyMethod(_SemiSLTechnique):
    def forward(self, x, **kwargs):
        return self.model(x)

    def compute_labeled_loss(self, pred, target):
        return F.cross_entropy(pred, target)

    def _loss_step(self, labeled_batch, unlabeled_batch):
        img_x, mask_x = labeled_batch
        # ... compute losses ...
        # Returns: (total_loss, labeled_loss, unlabeled_loss,
        #           pred_x, target_x, mask_ratio)
        return total, loss_x, loss_u, pred_x, mask_x, mask_ratio
```

**Provided free by the base class:**

| Method                              | Description                                                                                    |
| ----------------------------------- | ---------------------------------------------------------------------------------------------- |
| `setup(stage)`                      | Initializes the EMA teacher as a frozen deepcopy of the student                                |
| `forward_teacher(x)`                | No-grad EMA teacher forward pass                                                               |
| `_update_ema()`                     | Warm-up EMA update: `decay = min(1 - 1/(step+1), ema_decay)`                                   |
| `training_step(batch, idx)`         | Unpacks `{"labeled": …, "unlabeled": …}`, calls `_loss_step`, logs all losses and `mask_ratio` |
| `validation_step(batch, idx)`       | Default teacher forward + `val_loss` + `val_metrics`                                           |
| `_compute_metrics(y_hat, y, stage)` | torchmetrics logging helper (mirrors `SimpleSupervisedModel`)                                  |

**Constructor:**
```python
_SemiSLTechnique(
    model,                      # full encoder+head (not just backbone)
    learning_rate=1e-3,
    ema_decay=0.996,            # max EMA decay (warm-up from 0)
    conf_thresh=0.95,           # pseudo-label confidence threshold
    train_labeled_metrics=None, # dict[str, torchmetrics.Metric]
    val_metrics=None,           # dict[str, torchmetrics.Metric]
)
```

**`mask_ratio`** is always logged as `train_mask_ratio` — the fraction of unlabeled pixels that passed the confidence threshold. It's the primary diagnostic for pseudo-label quality during training.

#### `SemiSLDataModule`

Extends `MinervaDataModule` with a dual training stream. `train_dataloader()` returns a Lightning `CombinedLoader` so `training_step` receives:

```python
batch = {
    "labeled":   (img, mask),
    "unlabeled": (img_w, img_s1, img_s2, ignore_mask, box1, box2),
}
```

```python
from minerva_weakly.incomplete import SemiSLDataModule

dm = SemiSLDataModule(
    labeled_dataset=...,
    unlabeled_dataset=...,
    val_dataset=...,
    labeled_batch_size=2,
    unlabeled_batch_size=2,
    upsample_labeled=True,       # replicate labeled data to match unlabeled size
    combine_mode="max_size_cycle", # epoch length = unlabeled loader; labeled cycles
)
```

---

## UniMatch V2

A concrete implementation of `_SemiSLTechnique` for semantic segmentation, porting:

> *UniMatch V2: Pushing the Limit of Semi-Supervised Semantic Segmentation*  
> Yang et al., TPAMI 2025

Uses a DINOv2 ViT backbone with a DPT decoder head. The key training innovations:

- **CutMix** applied in-batch to both the strong views and the corresponding pseudo-labels.
- **Complementary Dropout** (`comp_drop=True`): the two strong views are processed in one forward pass with opposite channel dropout masks, forcing each view to rely on disjoint features.

### Model: `DPT`

```python
from minerva_weakly.models.semseg.dpt import DPT

model = DPT(
    encoder_size="base",                          # small | base | large | giant
    nclass=21,
    pretrained_backbone="./pretrained/dinov2_base.pth",
    lock_backbone=False,
)
```

Backbone sizes and their DPT configs:

| Size  | `features` | `out_channels`           | Intermediate layers |
| ----- | ---------- | ------------------------ | ------------------- |
| small | 64         | [48, 96, 192, 384]       | [2, 5, 8, 11]       |
| base  | 128        | [96, 192, 384, 768]      | [2, 5, 8, 11]       |
| large | 256        | [256, 512, 1024, 1024]   | [4, 11, 17, 23]     |
| giant | 384        | [1536, 1536, 1536, 1536] | [9, 19, 29, 39]     |

Pre-trained DINOv2 weights can be downloaded from Meta's DINOv2 repository.

### Technique: `UniMatchV2`

```python
from minerva_weakly.models.semseg.dpt import DPT
from minerva_weakly.incomplete import UniMatchV2, SemiSLDataModule
import lightning as L
from lightning.pytorch.strategies import DDPStrategy

model = DPT(
    encoder_size="base",
    nclass=21,
    pretrained_backbone="./pretrained/dinov2_base.pth",
)

technique = UniMatchV2(
    model=model,
    nclass=21,
    learning_rate=1e-4,
    lr_multi=40.0,       # head LR = learning_rate * lr_multi
    ema_decay=0.996,
    conf_thresh=0.95,
    ignore_index=255,
    val_multiplier=14,   # resize val images to nearest multiple of patch size
)

dm = SemiSLDataModule(
    labeled_dataset=labeled_ds,
    unlabeled_dataset=unlabeled_ds,
    val_dataset=val_ds,
    labeled_batch_size=2,
    unlabeled_batch_size=2,
)

trainer = L.Trainer(
    max_epochs=200,
    strategy=DDPStrategy(
        broadcast_buffers=False,      # required: each rank manages its own EMA buffers
        find_unused_parameters=True,  # required: comp_drop skips some channels
    ),
    sync_batchnorm=True,
)

trainer.fit(technique, dm)
```

**Logged metrics:**

| Key                    | Description                                        |
| ---------------------- | -------------------------------------------------- |
| `train_loss`           | Total loss (supervised + consistency)              |
| `train_labeled_loss`   | Supervised CE on labeled batch                     |
| `train_unlabeled_loss` | Average consistency loss across two strong views   |
| `train_mask_ratio`     | Fraction of unlabeled pixels passing `conf_thresh` |
| `val_loss`             | Cross-entropy on validation set (EMA teacher)      |
| `val_mIoU`             | Mean IoU × 100 (teacher, epoch-level, DDP-correct) |

**Optimizer:** AdamW, backbone group at `lr`, head group at `lr × lr_multi`.  
**LR schedule:** Polynomial decay `lr × (1 - step/total_steps)^0.9`, per step.

---

## Project Structure

```
minerva-weakly/
├── minerva_weakly/
│   ├── incomplete/          ← Semi-supervised learning
│   │   ├── base.py          ← _SemiSLTechnique
│   │   ├── data_module.py   ← SemiSLDataModule
│   │   └── unimatch_v2.py   ← UniMatchV2
│   ├── inexact/             ← Planned: coarse-label methods
│   ├── inaccurate/          ← Planned: noisy-label methods
│   └── models/              ← Model definitions (to be migrated to Minerva)
│       ├── backbone/
│       │   ├── dinov2.py        ← DINOv2 ViT (small/base/large/giant)
│       │   └── dinov2_layers/   ← Attention, MLP, PatchEmbed, etc.
│       ├── semseg/
│       │   └── dpt.py           ← DPT model (backbone + DPTHead)
│       └── util/
│           └── blocks.py        ← FeatureFusionBlock, _make_scratch
└── tests/
    └── incomplete/
        ├── test_base.py         ← _SemiSLTechnique + SemiSLDataModule tests
        └── test_unimatch_v2.py  ← UniMatchV2 smoke tests
```

> **Note:** `minerva_weakly/models/` is a temporary home. These will be migrated to the main Minerva library once stable.

---

## Running Tests

```bash
uv run pytest
```

---

## Relationship to Minerva

| Library          | Focus                                                                            |
| ---------------- | -------------------------------------------------------------------------------- |
| `minerva`        | Core ML framework: readers, datasets, data modules, supervised models, pipelines |
| `minerva-opt`    | Hyperparameter optimization and ablation studies                                 |
| `minerva-weakly` | Weakly supervised learning: incomplete, inexact, inaccurate supervision          |

`_SemiSLTechnique` is designed to mirror `_SSLTechnique` (Minerva 1.0 self-supervised interface) — same constructor pattern, same optional hooks (`technique_callbacks`, `technique_collate_fn`, `recommended_transforms`, `default_train_strategy`), same metric logging convention as `SimpleSupervisedModel`.

---

## References

- Zhou, Z.-H. (2018). *A brief introduction to weakly supervised learning.* National Science Review.
- Yang, L. et al. (2025). *UniMatch V2: Pushing the Limit of Semi-Supervised Semantic Segmentation.* TPAMI.
- Oquab, M. et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.* TMLR.
