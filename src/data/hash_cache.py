"""Perceptual hash (64-bit DCT pHash) + quality scores for every image of a uint8 cache.

usage: hash_cache.py <stem> [--workers 48]   ->  data/cache/<stem>_hash.npz (phash int64, brightness, sharpness)
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from prep_common import CACHE, SIZE, phash64, quality  # noqa: E402

ARR = None


def init(stem):
    global ARR
    path = os.path.join(CACHE, f"{stem}_{SIZE}.u8")
    n = os.path.getsize(path) // (SIZE * SIZE * 3)
    ARR = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, SIZE, SIZE, 3))


def work(rng):
    a, b = rng
    out = []
    for i in range(a, b):
        im = np.asarray(ARR[i])
        out.append((int(phash64(im)),) + quality(im))
    return a, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    init(a.stem)
    n = len(ARR)
    ph = np.zeros(n, np.int64)
    br = np.zeros(n, np.float32)
    sh = np.zeros(n, np.float32)
    chunks = [(i, min(n, i + 500)) for i in range(0, n, 500)]
    with Pool(a.workers, initializer=init, initargs=(a.stem,)) as pool:
        for k, (s, res) in enumerate(pool.imap_unordered(work, chunks)):
            for j, (h, b_, s_) in enumerate(res):
                ph[s + j], br[s + j], sh[s + j] = h, b_, s_
    np.savez(os.path.join(CACHE, f"{a.stem}_hash.npz"), phash=ph, brightness=br, sharpness=sh)
    print("done", a.stem, n)


if __name__ == "__main__":
    main()
