"""Decode HyperKvasir JPEGs once and store them as uint8 memmaps.

Training then reads raw tensors and performs every augmentation (crop, flip,
colour jitter, mixup/cutmix) on the GPU, so the dataloader is never the bottleneck.

Outputs (in data/cache/):
  ssl_{S}.u8      unlabeled images, (N, S, S, 3)
  cls_{S}.u8      labeled images,   (N, S, S, 3)  + cls_meta.csv
  seg_{S}.u8 / seg_{S}_mask.u8      Kvasir-SEG images/masks + seg_meta.csv
"""
import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HK = os.path.join(ROOT, "data", "hyperkvasir")
CACHE = os.path.join(ROOT, "data", "cache")


def _load(path, size, mode="RGB", resample=Image.BICUBIC):
    im = Image.open(path)
    im.draft(mode, (size * 2, size * 2))  # fast JPEG DCT downscale, keeps >= 2x target
    im = im.convert(mode)
    return np.asarray(im.resize((size, size), resample))


def _work(args):
    out, shape, idx, path, size, kind = args
    mm = np.memmap(out, dtype=np.uint8, mode="r+", shape=shape)
    if kind == "mask":
        m = _load(path, size, "L", Image.NEAREST)
        mm[idx] = (m > 127).astype(np.uint8)
    else:
        mm[idx] = _load(path, size)
    del mm
    return idx


def build(paths, out, size, kind="rgb", workers=48):
    shape = (len(paths), size, size) if kind == "mask" else (len(paths), size, size, 3)
    np.memmap(out, dtype=np.uint8, mode="w+", shape=shape).flush()
    jobs = [(out, shape, i, p, size, kind) for i, p in enumerate(paths)]
    with Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_work, jobs, chunksize=64)):
            if k % 10000 == 0:
                print(f"  {os.path.basename(out)}: {k}/{len(paths)}", flush=True)
    print(f"done {out} {shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seg-size", type=int, default=352)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--only", default="ssl,cls")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    only = a.only.split(",")

    if "cls" in only:
        # image-labels.csv: Video file (image id), Organ, Finding, Classification
        by_id = {os.path.splitext(os.path.basename(p))[0]: p
                 for p in glob.glob(os.path.join(HK, "labeled-images", "*", "*", "*", "*.jpg"))}
        rows = list(csv.DictReader(open(os.path.join(HK, "labeled-images", "image-labels.csv"))))
        rows = [r for r in rows if r["Video file"] in by_id]
        rows.sort(key=lambda r: (r["Finding"], r["Video file"]))
        classes = sorted({r["Finding"] for r in rows})
        with open(os.path.join(CACHE, "cls_meta.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "image_id", "organ", "finding", "category", "label"])
            for i, r in enumerate(rows):
                w.writerow([i, r["Video file"], r["Organ"], r["Finding"], r["Classification"],
                            classes.index(r["Finding"])])
        build([by_id[r["Video file"]] for r in rows],
              os.path.join(CACHE, f"cls_{a.size}.u8"), a.size, workers=a.workers)

    if "seg" in only:
        imgs = sorted(glob.glob(os.path.join(HK, "segmented-images", "images", "*.jpg")))
        masks = [p.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep) for p in imgs]
        assert all(os.path.exists(m) for m in masks)
        with open(os.path.join(CACHE, "seg_meta.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "image_id", "source"])
            for i, p in enumerate(imgs):
                w.writerow([i, os.path.splitext(os.path.basename(p))[0], "kvasir-seg"])
        build(imgs, os.path.join(CACHE, f"seg_{a.seg_size}.u8"), a.seg_size, workers=a.workers)
        build(masks, os.path.join(CACHE, f"seg_{a.seg_size}_mask.u8"), a.seg_size, "mask", a.workers)

    if "ssl" in only:
        paths = sorted(glob.glob(os.path.join(HK, "unlabeled-images", "images", "*.jpg")))
        with open(os.path.join(CACHE, "ssl_meta.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "image_id"])
            for i, p in enumerate(paths):
                w.writerow([i, os.path.splitext(os.path.basename(p))[0]])
        build(paths, os.path.join(CACHE, f"ssl_{a.size}.u8"), a.size, workers=a.workers)


if __name__ == "__main__":
    main()
