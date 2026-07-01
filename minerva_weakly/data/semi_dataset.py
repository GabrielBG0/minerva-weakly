"""Split-file-driven dataset for labeled/unlabeled/val streams.

Ported from UniMatch-V2's ``dataset/semi.py``. Kept as a plain
``torch.utils.data.Dataset`` rather than wrapped in Minerva's
``Reader``/``SimpleDataset`` abstractions, since those assume a single
per-item transform pipeline and don't fit this dataset's train_l/train_u/val
mode-switching (weak + two strong augmented views, CutMix box generation,
ignore-mask bookkeeping).
"""

from copy import deepcopy
import math
import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from minerva_weakly.data.transform import (
    blur,
    crop,
    hflip,
    normalize,
    obtain_cutmix_box,
    resize,
)


class SemiDataset(Dataset):
    """Dataset yielding labeled pairs, unlabeled augmented tuples, or val triples.

    Parameters
    ----------
    name : str
        Dataset name (e.g. ``'pascal'``, ``'cityscapes'``, ``'ade20k'``, ``'coco'``).
        Used only to select the ADE20K 1-indexed mask remap.
    root : str
        Root directory containing the images/masks referenced by the split file.
    mode : {'train_l', 'train_u', 'val'}
        ``'train_l'``: labeled pair ``(img, mask)``.
        ``'train_u'``: unlabeled tuple ``(img_w, img_s1, img_s2, ignore_mask,
        cutmix_box1, cutmix_box2)``.
        ``'val'``: ``(img, mask, id)``, no cropping/augmentation.
    size : int, optional
        Crop size for ``'train_l'``/``'train_u'`` modes.
    id_path : str, optional
        Path to a split file listing ``"image_path mask_path"`` lines (one
        column for ``'train_u'``). Required for ``'train_l'``/``'train_u'``.
    nsample : int, optional
        If set and greater than the split size, replicate ids to reach this
        many samples (matches the original UniMatch V2 ``nsample`` behavior).
        Prefer leaving this ``None`` and using ``SemiSLDataModule``'s own
        ``upsample_labeled`` mechanism instead, to avoid double-replication.
    """

    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name = name
        self.root = root
        self.mode = mode
        self.size = size

        if mode == "train_l" or mode == "train_u":
            with open(id_path, "r") as f:
                self.ids = f.read().splitlines()
            if mode == "train_l" and nsample is not None and nsample > len(self.ids):
                self.ids *= math.ceil(nsample / len(self.ids))
                self.ids = self.ids[:nsample]
        else:
            with open("splits/%s/val.txt" % name, "r") as f:
                self.ids = f.read().splitlines()

    def __getitem__(self, item):
        id = self.ids[item]
        img = Image.open(os.path.join(self.root, id.split(" ")[0])).convert("RGB")
        if self.mode == "train_u":
            mask = Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))
        else:
            mask = Image.fromarray(
                np.array(Image.open(os.path.join(self.root, id.split(" ")[1])))
            )
            if self.name == "ade20k":
                # Raw annotations are 1-indexed (0=void, 1-150=classes).
                # Remap to 0-indexed (0-149=classes, 255=ignore).
                arr = np.array(mask).astype(np.int32) - 1
                arr[arr < 0] = 255
                mask = Image.fromarray(arr.astype(np.uint8))

        if self.mode == "val":
            img, mask = normalize(img, mask)
            return img, mask, id

        img, mask = resize(img, mask, (0.5, 2.0))
        ignore_value = 254 if self.mode == "train_u" else 255
        img, mask = crop(img, mask, self.size, ignore_value)
        img, mask = hflip(img, mask, p=0.5)

        if self.mode == "train_l":
            return normalize(img, mask)

        img_w, img_s1, img_s2 = deepcopy(img), deepcopy(img), deepcopy(img)

        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = blur(img_s1, p=0.5)
        cutmix_box1 = obtain_cutmix_box(img_s1.size[0], p=0.5)

        if random.random() < 0.8:
            img_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s2)
        img_s2 = transforms.RandomGrayscale(p=0.2)(img_s2)
        img_s2 = blur(img_s2, p=0.5)
        cutmix_box2 = obtain_cutmix_box(img_s2.size[0], p=0.5)

        ignore_mask = Image.fromarray(np.zeros((mask.size[1], mask.size[0])))

        img_s1, ignore_mask = normalize(img_s1, ignore_mask)
        img_s2 = normalize(img_s2)

        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 254] = 255

        return normalize(img_w), img_s1, img_s2, ignore_mask, cutmix_box1, cutmix_box2

    def __len__(self):
        return len(self.ids)
