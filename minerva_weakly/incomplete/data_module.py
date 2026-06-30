import math
from typing import Optional

from lightning.pytorch.utilities import CombinedLoader
from minerva.data.data_modules.base import MinervaDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset


class SemiSLDataModule(MinervaDataModule):
    """Data module for semi-supervised learning.

    Extends ``MinervaDataModule`` with a dual training stream: a labeled
    dataset (with ground-truth targets) and an unlabeled dataset (with
    weak + strong augmented views and optional auxiliary tensors).

    ``train_dataloader()`` returns a Lightning ``CombinedLoader`` so that
    the ``batch`` argument in ``training_step`` is::

        batch = {
            'labeled':   labeled_batch,     # e.g. (img, mask)
            'unlabeled': unlabeled_batch,   # method-specific tuple
        }

    Validation and test dataloaders are inherited from ``MinervaDataModule``.

    Parameters
    ----------
    labeled_dataset : Dataset
        Dataset yielding ``(input, target)`` tuples.
    unlabeled_dataset : Dataset
        Dataset yielding method-specific unlabeled tuples (e.g. weak view +
        strong views + augmentation metadata).
    val_dataset : Dataset, optional
        Validation split. If ``None``, ``val_dataloader`` is disabled.
    test_dataset : Dataset, optional
        Test split. If ``None``, ``test_dataloader`` is disabled.
    labeled_batch_size : int
        Batch size for the labeled loader. Default 1.
    unlabeled_batch_size : int
        Batch size for the unlabeled loader. Default 1.
    num_workers : int
        Worker count for all dataloaders.
    drop_last : bool
        Drop incomplete batches. Recommended for SSL to avoid imbalanced
        CutMix batches and unstable EMA updates.
    upsample_labeled : bool
        If ``True`` (default), replicate the labeled dataset until its length
        matches the unlabeled dataset, reproducing the ``nsample`` behaviour
        in UniMatch V2. Set to ``False`` to let ``CombinedLoader`` cycle the
        labeled loader implicitly.
    combine_mode : str
        Mode for ``CombinedLoader``. Default ``'max_size_cycle'``: epoch
        length is governed by the longer (unlabeled) loader while the shorter
        labeled loader cycles. Do NOT use ``'min_size'``; it discards most
        unlabeled data when the labeled split is small.
    pin_memory : bool
        Pin memory for faster GPU transfers.
    """

    def __init__(
        self,
        labeled_dataset: Dataset,
        unlabeled_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        test_dataset: Optional[Dataset] = None,
        labeled_batch_size: int = 1,
        unlabeled_batch_size: int = 1,
        num_workers: int = 0,
        drop_last: bool = False,
        upsample_labeled: bool = True,
        combine_mode: str = "max_size_cycle",
        pin_memory: bool = True,
    ) -> None:
        # Pass val/test to the parent; we manage the training stream ourselves.
        super().__init__(
            train_dataset=None,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            batch_size=labeled_batch_size,
            num_workers=num_workers,
            drop_last=drop_last,
        )

        # MinervaDataModule.__init__ sets self.train_dataloader = None at the
        # instance level when train_dataset is None, shadowing our class method.
        # Remove the instance attribute so Python's MRO resolves to our override.
        if "train_dataloader" in self.__dict__:
            del self.__dict__["train_dataloader"]

        if upsample_labeled:
            labeled_dataset = self._upsample_to(labeled_dataset, len(unlabeled_dataset))

        self._labeled_dataset = labeled_dataset
        self._unlabeled_dataset = unlabeled_dataset
        self._labeled_batch_size = labeled_batch_size
        self._unlabeled_batch_size = unlabeled_batch_size
        self._num_workers = num_workers
        self._drop_last = drop_last
        self._combine_mode = combine_mode
        self._pin_memory = pin_memory

    @staticmethod
    def _upsample_to(dataset: Dataset, target_size: int) -> Dataset:
        """Replicate ``dataset`` until it has exactly ``target_size`` samples.

        Uses ``ConcatDataset`` for O(1) memory overhead, then trims via
        ``Subset``. Reproduces the ``ids *= ceil(nsample / len(ids))`` idiom
        used in the UniMatch V2 ``SemiDataset``.
        """
        current = len(dataset)
        if current >= target_size:
            return dataset
        n_repeat = math.ceil(target_size / current)
        extended = ConcatDataset([dataset] * n_repeat)
        return Subset(extended, list(range(target_size)))

    def train_dataloader(self) -> CombinedLoader:
        """Return a ``CombinedLoader`` delivering ``{'labeled': …, 'unlabeled': …}`` batches."""
        labeled_loader = DataLoader(
            self._labeled_dataset,
            batch_size=self._labeled_batch_size,
            shuffle=True,
            num_workers=self._num_workers,
            drop_last=self._drop_last,
            pin_memory=self._pin_memory,
        )
        unlabeled_loader = DataLoader(
            self._unlabeled_dataset,
            batch_size=self._unlabeled_batch_size,
            shuffle=True,
            num_workers=self._num_workers,
            drop_last=self._drop_last,
            pin_memory=self._pin_memory,
        )
        return CombinedLoader(
            {"labeled": labeled_loader, "unlabeled": unlabeled_loader},
            mode=self._combine_mode,
        )
