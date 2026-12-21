"""Datasets of the IMAVIS study: labelled (downstream) sets, their split files, and unlabelled pre-training pools.

Labelled set <ds>: data/cache/<file>_256.u8 + <file>_meta.csv (columns idx, label, finding, group, ...).
Split <ds>/<name>: data/splits/<ds>__<name>.csv (idx, fold, label; label -1 = image not used) and
                   data/splits/<ds>__<name>.json ({"classes": [...], "scheme": "cv" | "two", ...}).
    scheme "cv" : test on fold k, train on the other folds;
    scheme "two": train on fold k, test on the other fold (official two-fold protocols).
Pool <name>: list of memmap sources; video sources carry (video id, time) so that temporal neighbours can be
             drawn; a keep-mask file data/splits/pool_<name>_keep.npy removes near-duplicates of labelled
             test images and unusable frames.
"""
import csv
import json
import os

import numpy as np

from .utils import CACHE, ROOT

SPLITS = os.path.join(ROOT, "data", "splits")

LABELLED = {  # dataset -> cache stem
    "hk": "cls",          # HyperKvasir labelled images
    "kc": "kc",           # Kvasir-Capsule labelled frames
    "gv": "gv",           # GastroVision
    "kv2": "kv2",         # Kvasir v2
    "ucf": "ucf101",      # UCF101 frames (8 per clip); label per clip
}

POOLS = {  # pool -> list of (cache stem, kind)
    "hk": [("ssl", "image"), ("hk_video", "video")],
    "hk_img": [("ssl", "image")],
    "kc": [("kc_video", "video")],
    "ucf": [("ucf101", "video")],
    "hk_kc": [("ssl", "image"), ("hk_video", "video"), ("kc_video", "video")],
}


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def open_u8(stem, size=256):
    path = os.path.join(CACHE, f"{stem}_{size}.u8")
    n = os.path.getsize(path) // (size * size * 3)
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, size, size, 3))


def load_split(ds, name):
    """-> arr, labels (remapped, -1 unused), fold, classes, info, meta rows."""
    stem = LABELLED[ds]
    arr = open_u8(stem)
    meta = read_rows(os.path.join(CACHE, f"{stem}_meta.csv"))
    sp = read_rows(os.path.join(SPLITS, f"{ds}__{name}.csv"))
    info = json.load(open(os.path.join(SPLITS, f"{ds}__{name}.json")))
    n = len(arr)
    labels = np.full(n, -1, np.int64)
    fold = np.full(n, -1, np.int64)
    for r in sp:
        i = int(r["idx"])
        labels[i] = int(r["label"])
        fold[i] = int(r["fold"])
    return arr, labels, fold, info["classes"], info, meta


def train_test(labels, fold, k, scheme):
    use = labels >= 0
    if scheme == "two":
        return np.where(use & (fold == k))[0], np.where(use & (fold != k) & (fold >= 0))[0]
    return np.where(use & (fold != k) & (fold >= 0))[0], np.where(use & (fold == k))[0]


class Pool:
    """Concatenation of memmap sources with video ids and timestamps (images: video id -1)."""

    def __init__(self, name, size=256):
        self.arrays, self.offsets = [], []
        vids, ts, starts, ends = [], [], [], []
        off = 0
        vid_base = 0
        for stem, kind in POOLS[name]:
            a = open_u8(stem, size)
            self.arrays.append(a)
            self.offsets.append(off)
            n = len(a)
            if kind == "video":
                rows = read_rows(os.path.join(CACHE, f"{stem}_meta.csv"))
                assert len(rows) == n, (stem, len(rows), n)
                names = [r["video_id"] for r in rows]
                uniq = {v: i for i, v in enumerate(dict.fromkeys(names))}
                v = np.array([uniq[x] for x in names], np.int64) + vid_base
                t = np.array([float(r["t_sec"]) for r in rows], np.float32)
                vid_base += len(uniq)
            else:
                v = np.full(n, -1, np.int64)
                t = np.zeros(n, np.float32)
            vids.append(v)
            ts.append(t)
            off += n
        self.n = off
        self.video = np.concatenate(vids)
        self.t = np.concatenate(ts)
        # first / last global index of each frame's video (images: themselves)
        self.vstart = np.arange(self.n)
        self.vend = np.arange(self.n)
        isv = self.video >= 0
        if isv.any():
            idx = np.where(isv)[0]
            v = self.video[idx]
            brk = np.r_[0, np.where(np.diff(v) != 0)[0] + 1, len(idx)]
            for a, b in zip(brk[:-1], brk[1:]):
                self.vstart[idx[a:b]] = idx[a]
                self.vend[idx[a:b]] = idx[b - 1]
        keep_path = os.path.join(SPLITS, f"pool_{name}_keep.npy")
        self.keep = np.load(keep_path) if os.path.exists(keep_path) else np.ones(self.n, bool)
        assert len(self.keep) == self.n
        self.n_videos = vid_base

    def read(self, gidx):
        """uint8 batch (B, S, S, 3) for sorted-or-not global indices."""
        gidx = np.asarray(gidx)
        out = np.empty((len(gidx),) + self.arrays[0].shape[1:], np.uint8)
        src = np.searchsorted(np.array(self.offsets), gidx, side="right") - 1
        for s in np.unique(src):
            m = np.where(src == s)[0]
            rows = gidx[m] - self.offsets[s]
            order = np.argsort(rows)
            out[m[order]] = self.arrays[s][rows[order]]
        return out

    def neighbour(self, gidx, max_gap, rng):
        """A frame of the same video within +-max_gap seconds (uniform over the window); images: themselves."""
        gidx = np.asarray(gidx)
        out = gidx.copy()
        if max_gap <= 0:
            return out
        isv = self.video[gidx] >= 0
        for j in np.where(isv)[0]:
            i = gidx[j]
            lo, hi = self.vstart[i], self.vend[i]
            t0 = self.t[i]
            a = np.searchsorted(self.t[lo:hi + 1], t0 - max_gap, side="left") + lo
            b = np.searchsorted(self.t[lo:hi + 1], t0 + max_gap, side="right") - 1 + lo
            if b > a:
                k = rng.integers(a, b)  # b - a candidates other than the anchor: skip over it
                out[j] = k if k < i else k + 1
        return out
