"""Build the 256-px caches of the labelled (downstream) image datasets.

usage: prep_labelled.py kv2 | kc | gv
  kv2  Kvasir v2 (8 classes x 1,000 images)             raw/kvasir_v2/kvasir-dataset-v2/<class>/*.jpg
  kc   Kvasir-Capsule labelled frames (14 classes)       raw/kvasir_capsule/labelled_images/<class>/*.jpg
  gv   GastroVision (27 classes, 8,000 images)           raw/gastrovision/Gastrovision/<class>/*.jpg
Output: data/cache/<ds>_256.u8 + <ds>_meta.csv (idx, file, finding, video_id, frame, sha256, phash, brightness, sharpness).
"""
import csv
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from prep_common import CACHE, DATA, SIZE, phash64, quality, sha256_file, write_csv  # noqa: E402

RAW = os.path.join(DATA, "raw")


def load(path):
    im = Image.open(path)
    im.draft("RGB", (SIZE * 2, SIZE * 2))
    return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))


def work(args):
    out, n, i, path = args
    mm = np.memmap(out, dtype=np.uint8, mode="r+", shape=(n, SIZE, SIZE, 3))
    im = load(path)
    mm[i] = im
    del mm
    b, s = quality(im)
    return i, sha256_file(path), int(phash64(im)), b, s


def files(ds):
    if ds == "kv2":
        root = glob.glob(os.path.join(RAW, "kvasir_v2", "**", "kvasir-dataset-v2"), recursive=True)[0]
        return [(p, os.path.basename(os.path.dirname(p)), "", "") for p in sorted(glob.glob(os.path.join(root, "*", "*.jpg")))]
    if ds == "kc":
        root = glob.glob(os.path.join(RAW, "kvasir_capsule", "**", "labelled_images"), recursive=True)[0]
        out = []
        for p in sorted(glob.glob(os.path.join(root, "*", "*.jpg"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            vid, _, fr = stem.rpartition("_")
            out.append((p, os.path.basename(os.path.dirname(p)), vid, fr))
        return out
    if ds == "gv":
        root = glob.glob(os.path.join(RAW, "gastrovision", "**", "Gastrovision"), recursive=True)[0]
        return [(p, os.path.basename(os.path.dirname(p)), "", "") for p in sorted(glob.glob(os.path.join(root, "*", "*.jpg")))]
    raise ValueError(ds)


def main():
    ds = sys.argv[1]
    fl = files(ds)
    n = len(fl)
    print(ds, n, "images", flush=True)
    out = os.path.join(CACHE, f"{ds}_{SIZE}.u8")
    np.memmap(out, dtype=np.uint8, mode="w+", shape=(n, SIZE, SIZE, 3)).flush()
    res = {}
    with Pool(40) as pool:
        for k, r in enumerate(pool.imap_unordered(work, [(out, n, i, f[0]) for i, f in enumerate(fl)], chunksize=32)):
            res[r[0]] = r[1:]
            if k % 5000 == 0:
                print(k, n, flush=True)
    rows = []
    for i, (p, cls, vid, fr) in enumerate(fl):
        sha, ph, b, s = res[i]
        rows.append(dict(idx=i, file=os.path.basename(p), finding=cls, video_id=vid, frame=fr, sha256=sha, phash=ph,
                         brightness=round(b, 4), sharpness=round(s, 4)))
    write_csv(os.path.join(CACHE, f"{ds}_meta.csv"), rows,
              ["idx", "file", "finding", "video_id", "frame", "sha256", "phash", "brightness", "sharpness"])
    np.savez(os.path.join(CACHE, f"{ds}_hash.npz"), phash=np.array([r["phash"] for r in rows], np.int64),
             brightness=np.array([r["brightness"] for r in rows], np.float32),
             sharpness=np.array([r["sharpness"] for r in rows], np.float32))
    print("done", ds, n)


if __name__ == "__main__":
    main()
