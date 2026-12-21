"""Shared helpers for building the uint8 caches of the IMAVIS study.

Every dataset is stored as one memmap of 256 x 256 RGB images (full frame, bicubic resize, the same
preprocessing as the HyperKvasir caches) plus a CSV with one row per image. Each row carries
the identifiers needed for leakage-free splitting (video / clip / group id where available), a
64-bit perceptual hash (DCT pHash) for near-duplicate detection and two simple quality scores.
"""
import csv
import hashlib
import os

import numpy as np
from scipy.fft import dctn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "cache")
SIZE = 256


def phash64(img_u8):
    """DCT perceptual hash (64 bits) of an RGB uint8 image, returned as a signed int64."""
    g = img_u8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    # area-average down to 32 x 32
    h, w = g.shape
    g = g[: h - h % 32, : w - w % 32].reshape(32, h // 32, 32, w // 32).mean(axis=(1, 3))
    d = dctn(g, norm="ortho")[:8, :8].flatten()
    bits = d[1:] > np.median(d[1:])
    bits = np.concatenate([[d[0] > 0], bits])
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return np.int64(np.uint64(v).astype(np.int64))


def quality(img_u8):
    """(brightness in [0,1], sharpness = variance of a Laplacian on the grey image)."""
    g = img_u8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(g.mean()), float(lap.var() * 1e3)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def concat_parts(part_files, out_path):
    """Concatenate per-item uint8 .npy arrays (n_i, S, S, 3) into one memmap; returns offsets."""
    n = [np.load(p, mmap_mode="r").shape[0] for p in part_files]
    total = int(sum(n))
    mm = np.memmap(out_path, dtype=np.uint8, mode="w+", shape=(total, SIZE, SIZE, 3))
    off = 0
    offs = []
    for p, k in zip(part_files, n):
        mm[off:off + k] = np.load(p, mmap_mode="r")
        offs.append(off)
        off += k
    mm.flush()
    del mm
    return offs, n
