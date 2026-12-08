# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

from typing import Callable, Iterable, Optional

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, Sampler


class RandomSubsetSampler(Sampler):
    """Per-epoch random subset sampler (SAM3FT-001 round-5, multi-worker deterministic).

    Each epoch shuffles ALL dataset indices and yields the first `size_per_epoch`
    of them: no repeats within an epoch, and a fresh random subset every epoch.

    ROUND-5 CHANGE (fixed-base seeding, required for num_workers > 0):
    r4 seeded with `torch.initial_seed() + epoch`. With num_workers>0 each
    DataLoader worker process has its OWN `torch.initial_seed()`, so different
    workers would draw different first-704 subsets -> the "exactly 704 unique
    images / 44 loader batches per epoch" semantics breaks.
    We now seed a dedicated torch.Generator with a FIXED base (BASE_SEED + epoch),
    independent of any process's initial_seed. Every worker (and the main
    process) therefore produces the IDENTICAL 704-index permutation for a given
    epoch; the DataLoader then shards those 704 indices across its workers, so
    the epoch samples each of the 704 images exactly once in 44 batches (16 each).
    """

    BASE_SEED = 12345  # fixed base independent of worker initial_seed

    def __init__(self, data_source, size_per_epoch: int):
        self.data_source = data_source
        self.size_per_epoch = int(size_per_epoch)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return min(self.size_per_epoch, len(self.data_source))

    def __iter__(self):
        n = len(self.data_source)
        size = min(self.size_per_epoch, n)
        g = torch.Generator()
        g.manual_seed(RandomSubsetSampler.BASE_SEED + self.epoch)
        perm = torch.randperm(n, generator=g).tolist()
        return iter(perm[:size])


class TorchDataset:
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        num_workers: int,
        shuffle: bool,
        pin_memory: bool,
        drop_last: bool,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        enable_distributed_sampler=True,
        size_per_epoch: Optional[int] = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        assert not isinstance(self.dataset, IterableDataset), "Not supported yet"
        if size_per_epoch is not None:
            self.sampler = RandomSubsetSampler(self.dataset, size_per_epoch=size_per_epoch)
        elif enable_distributed_sampler:
            self.sampler = DistributedSampler(self.dataset, shuffle=self.shuffle)
        else:
            self.sampler = None

    def get_loader(self, epoch) -> Iterable:
        if self.sampler:
            self.sampler.set_epoch(epoch)
        if hasattr(self.dataset, "epoch"):
            # pyrefly: ignore [missing-attribute]
            self.dataset.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        # SAM3FT-001 round-5 (rev5.1): container /dev/shm == 64M (cannot remount: no
        # CAP_SYS_ADMIN), so torch's default file_descriptor sharing for large
        # 1008^2 batches overflows it (ENOSPC -> SIGBUS) with num_workers>0.
        # Redirect cross-process tensor sharing to the filesystem (/tmp, big) via
        # torch.multiprocessing file_system strategy (idempotent, process-global,
        # inherited by DataLoader workers). Lead-approved + user-confirmed change.
        torch.multiprocessing.set_sharing_strategy("file_system")

        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
            sampler=self.sampler,
            collate_fn=self.collate_fn,
            worker_init_fn=self.worker_init_fn,
        )
