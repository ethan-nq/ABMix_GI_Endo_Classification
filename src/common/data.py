"""Memmap-backed datasets that return whole uint8 batches (augmentation happens on GPU)."""
import os

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler, RandomSampler, SequentialSampler

from .utils import CACHE, read_csv


def open_memmap(name, shape_tail):
    path = os.path.join(CACHE, name)
    n = os.path.getsize(path) // int(np.prod(shape_tail))
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, *shape_tail))


class BatchMemmap(Dataset):
    """__getitem__ takes a list of indices and returns a uint8 batch (+ optional extras)."""

    def __init__(self, arrays, index=None, extras=None):
        self.arrays = arrays  # list of memmaps with the same first dim
        self.index = np.arange(len(arrays[0])) if index is None else np.asarray(index)
        self.extras = extras or {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, ids):
        ids = np.asarray(ids)
        order = np.argsort(self.index[ids])  # sorted reads are faster on memmaps
        rows = self.index[ids][order]
        out = [torch.from_numpy(np.ascontiguousarray(a[rows])) for a in self.arrays]
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        out = [o[torch.from_numpy(inv)] for o in out]
        ex = {k: torch.as_tensor(np.asarray(v)[self.index[ids]]) for k, v in self.extras.items()}
        return out, ex


def make_loader(ds, batch_size, train=True, workers=8, drop_last=True, seed=0, sampler=None):
    if sampler is None:
        if torch.distributed.is_initialized():
            sampler = DistributedSampler(range(len(ds)), shuffle=train, seed=seed, drop_last=drop_last)
        else:
            sampler = RandomSampler(range(len(ds))) if train else SequentialSampler(range(len(ds)))
    bs = BatchSampler(sampler, batch_size, drop_last=drop_last and train)
    return DataLoader(ds, sampler=bs, batch_size=None, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)


# ---------------------------------------------------------------------------------------------
def ssl_arrays(size=256):
    return [open_memmap(f"ssl_{size}.u8", (size, size, 3))]


def cls_meta():
    rows = read_csv(os.path.join(CACHE, "cls_meta.csv"))
    labels = np.array([int(r["label"]) for r in rows])
    classes = []
    for r in rows:
        if r["finding"] not in classes:
            classes.append(r["finding"])
    classes = sorted(classes)
    return rows, labels, classes


def cls_arrays(size=256):
    return [open_memmap(f"cls_{size}.u8", (size, size, 3))]


def seg_arrays(size=352, prefix="seg"):
    return [open_memmap(f"{prefix}_{size}.u8", (size, size, 3)), open_memmap(f"{prefix}_{size}_mask.u8", (size, size))]


# ---------------------------------------------------------------------------------------------
RARE7 = ["hemorrhoids", "ileum", "ulcerative-colitis-grade-1-2", "ulcerative-colitis-grade-2-3",
         "ulcerative-colitis-grade-0-1", "barretts", "barretts-short-segment"]


def load_split(protocol=16, split="five"):
    """Labels, class names, fold id per image and a keep-mask.

    protocol 16: the 7 rarest findings (< 60 images each) are removed, as in prior HyperKvasir work; protocol 23: all classes.
    split 'five': the stratified 5-fold split distributed with HyperKvasir (5_fold_split.csv);
    split 'two' : the official 2-fold split (2_fold_split.csv).
    """
    from .utils import ROOT
    rows, labels, classes = cls_meta()
    fn = {"five": "5_fold_split.csv", "two": "2_fold_split.csv"}[split]
    fold_of = {}
    with open(os.path.join(ROOT, "data", "splits", fn)) as f:
        next(f)
        for line in f:
            name, _, k = line.strip().split(";")
            fold_of[os.path.splitext(name)[0]] = int(k)
    fold = np.array([fold_of[r["image_id"]] for r in rows])
    keep = np.ones(len(rows), bool)
    if protocol == 16:
        keep = np.array([r["finding"] not in RARE7 for r in rows])
        classes = [c for c in classes if c not in RARE7]
        remap = {c: i for i, c in enumerate(classes)}
        labels = np.array([remap.get(r["finding"], -1) for r in rows])
    return labels, classes, fold, keep
