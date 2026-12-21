"""Leakage-aware splits and pre-training keep-masks (needs <stem>_emb.npy and <stem>_hash.npz).

Near-duplicates. Embeddings are centred (mean of the two sets compared) and L2-normalised; two images are
near-duplicates if  cos >= COS,  or  (Hamming(pHash) <= HAM and cos >= COS_HASH). The threshold was set by
inspecting pairs in cosine bands 0.70-0.95 on HyperKvasir: from about 0.85 up, pairs show the same scene of the
same procedure (adjacent frames); raw (uncentred) ImageNet features are useless here (all pairs have cos > 0.8).
Within a dataset, near-duplicate edges form groups (connected components); a group never crosses folds.

Splits written to data/splits/<ds>__<name>.{csv,json}
  hk  : g5_16  grouped stratified 5-fold, 16 classes (main)     five16 official 5-fold, 16 classes
        two23  official 2-fold, 23 classes
  kc  : vg2    video-grouped stratified 2-fold, 11 classes (main) off2 official 2-fold
  gv  : g5     grouped stratified 5-fold, 22 classes (main)     off   official train+val / test
  kv2 : g5     grouped stratified 5-fold, 8 classes
  ucf : s1     official split 1 (group-disjoint), 101 classes; label per clip, 8 frames per clip
Pool keep-masks data/splits/pool_<pool>_keep.npy: drop dark/blurred frames and every pool image that is a
near-duplicate of any labelled image of hk/kc/gv/kv2 (all of them are test images in some protocol);
UCF101 pool: training clips of split 1 only.
A report of the leakage in the official splits is written to runs/analysis/leakage.json.
"""
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.registry import POOLS, SPLITS, read_rows  # noqa: E402
from common.utils import CACHE, ROOT, RUNS  # noqa: E402

COS, HAM, COS_HASH = 0.85, 2, 0.70
DARK, BLUR = 0.08, 4.0
RAW = os.path.join(ROOT, "data", "raw")
UCF_SPLITS = os.path.join(RAW, "ucf101", "x", "ucfTrainTestlist")
TAB = np.array([bin(i).count("1") for i in range(256)], np.uint8)
RARE7 = ["hemorrhoids", "ileum", "ulcerative-colitis-grade-1-2", "ulcerative-colitis-grade-2-3",
         "ulcerative-colitis-grade-0-1", "barretts", "barretts-short-segment"]


def ham(a, b):
    x = (a.view(np.uint64) ^ b.view(np.uint64)).view(np.uint8).reshape(-1, 8)
    return TAB[x].sum(1)


def emb(stem):
    return torch.from_numpy(np.load(os.path.join(CACHE, f"{stem}_emb.npy"))).cuda().float()


def centred(EA, EB=None):
    mu = EA.mean(0) if EB is None else torch.cat([EA, EB]).mean(0)
    f = lambda E: torch.nn.functional.normalize(E - mu, dim=1)  # noqa: E731
    return (f(EA), f(EA)) if EB is None else (f(EA), f(EB))


def hashes(stem):
    return np.load(os.path.join(CACHE, f"{stem}_hash.npz"))


TAB_T = None


def gpu_ham(a, b):
    """Hamming distance between int64 pHashes (torch, same shape)."""
    global TAB_T
    if TAB_T is None:
        TAB_T = torch.as_tensor(TAB, device="cuda", dtype=torch.int16)
    return TAB_T[(a ^ b).contiguous().view(torch.uint8).long()].view(-1, 8).sum(1)


@torch.no_grad()
def scan(stemA, stemB=None, mode="pairs", block=1024):
    """Near-duplicates between the images of stemA and stemB (within stemA if stemB is None).

    mode "pairs": (i, j, cos, ham) of all near-duplicate pairs (i < j within a set);
    mode "any"  : boolean mask over stemA, True if the image has a near-duplicate in stemB.
    Candidates (cos >= COS_HASH) are filtered on the GPU block by block, so that large, self-similar sets
    (capsule frames) never materialise their candidate lists.
    """
    same = stemB is None
    EA, EB = centred(emb(stemA), None if same else emb(stemB))
    hA = torch.as_tensor(hashes(stemA)["phash"], device="cuda")
    hB = hA if same else torch.as_tensor(hashes(stemB)["phash"], device="cuda")
    out, mask = [], torch.zeros(len(EA), dtype=torch.bool, device="cuda")
    for s in range(0, len(EA), block):
        sim = EA[s:s + block] @ EB.T
        ii, jj = torch.where(sim >= COS_HASH)
        ii = ii + s
        if same:
            k = ii < jj
            ii, jj = ii[k], jj[k]
        cs = sim[ii - s, jj]
        hd = gpu_ham(hA[ii], hB[jj])
        k = (cs >= COS) | (hd <= HAM)
        ii, jj, cs, hd = ii[k], jj[k], cs[k], hd[k]
        if mode == "any":
            mask[ii] = True
            if same:
                mask[jj] = True
        else:
            out.append(torch.stack([ii.double(), jj.double(), cs.double(), hd.double()], 1).cpu())
    if mode == "any":
        return mask.cpu().numpy()
    o = torch.cat(out).numpy() if out else np.zeros((0, 4))
    return o[:, 0].astype(np.int64), o[:, 1].astype(np.int64), o[:, 2], o[:, 3].astype(np.int64)


def near_dups(stemA, stemB=None):
    return scan(stemA, stemB, "pairs")


def groups_from(n, i, j, base=None):
    """Connected components of the near-duplicate graph, optionally merged with given groups."""
    rows, cols = list(i), list(j)
    if base is not None:  # link items sharing a base group (e.g. same video)
        first = {}
        for k, g in enumerate(base):
            if g in first:
                rows.append(first[g])
                cols.append(k)
            else:
                first[g] = k
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def write_split(ds, name, labels, fold, classes, scheme, note, extra=None):
    os.makedirs(SPLITS, exist_ok=True)
    with open(os.path.join(SPLITS, f"{ds}__{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "fold", "label"])
        for k in range(len(labels)):
            if labels[k] >= 0 and fold[k] >= 0:
                w.writerow([k, int(fold[k]), int(labels[k])])
    info = {"classes": classes, "scheme": scheme, "note": note,
            "n": int(((labels >= 0) & (fold >= 0)).sum()),
            "per_fold": {int(k): int(v) for k, v in Counter(fold[(labels >= 0) & (fold >= 0)]).items()}}
    info.update(extra or {})
    json.dump(info, open(os.path.join(SPLITS, f"{ds}__{name}.json"), "w"), indent=1)
    print(ds, name, info["n"], info["per_fold"], flush=True)


def sgkf(labels, groups, k, seed=0):
    fold = np.full(len(labels), -1)
    use = np.where(labels >= 0)[0]
    for f, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(use, labels[use], groups[use])):
        fold[use[te]] = f
    return fold


def leakage(name, fold, i, j, labels, scheme):
    """Near-duplicate pairs that cross folds, and test images with a near-duplicate in their training set."""
    use = (labels[i] >= 0) & (labels[j] >= 0) & (fold[i] >= 0) & (fold[j] >= 0)
    i, j = i[use], j[use]
    cross = fold[i] != fold[j]
    return {"split": name, "pairs": int(len(i)), "cross_fold_pairs": int(cross.sum()),
            "cross_fold_same_class": int((cross & (labels[i] == labels[j])).sum()),
            "images_with_cross_fold_duplicate": int(len(np.unique(np.r_[i[cross], j[cross]]))),
            "n_images": int(((labels >= 0) & (fold >= 0)).sum())}


def main():
    only = set(sys.argv[1:])  # e.g. "gv": rebuild only these sections, keep the rest of the report
    want = lambda k: not only or k in only  # noqa: E731
    rp = os.path.join(RUNS, "analysis", "leakage.json")
    report = json.load(open(rp)) if only and os.path.exists(rp) else {}
    # ---------------- HyperKvasir labelled
    if want("hk"):
        hk_section(report)
    if want("kc"):
        kc_section(report)
    if want("gv"):
        gv_section(report)
    if want("kv2"):
        kv2_section(report)
    if want("ucf"):
        ucf_section(report)
    if want("pool"):
        pool_section(report)
    os.makedirs(os.path.join(RUNS, "analysis"), exist_ok=True)
    json.dump(report, open(rp, "w"), indent=1)
    print(json.dumps(report, indent=1)[:4000])


def hk_section(report):
    rows = read_rows(os.path.join(CACHE, "cls_meta.csv"))
    n = len(rows)
    find = np.array([r["finding"] for r in rows])
    c23 = sorted(set(find))
    c16 = [c for c in c23 if c not in RARE7]
    y23 = np.array([c23.index(f) for f in find])
    y16 = np.array([c16.index(f) if f in c16 else -1 for f in find])
    i, j, c, h = near_dups("cls")
    grp = groups_from(n, i, j)
    report["hk_duplicates"] = {"pairs": int(len(i)), "groups_gt1": int(sum(v > 1 for v in Counter(grp).values())),
                               "images_in_groups": int(sum(v for v in Counter(grp).values() if v > 1))}
    np.save(os.path.join(SPLITS, "hk_dup_pairs.npy"), np.stack([i, j, (c * 1e4).astype(int), h], 1))
    off = {}
    for fn, key in (("5_fold_split.csv", "five"), ("2_fold_split.csv", "two")):
        fo = {}
        for line in open(os.path.join(SPLITS, fn)).read().splitlines()[1:]:
            nm, _, k = line.split(";")
            fo[os.path.splitext(nm)[0]] = int(k)
        off[key] = np.array([fo.get(r["image_id"], -1) for r in rows])
    g5 = sgkf(y16, grp, 5)
    write_split("hk", "g5_16", y16, g5, c16, "cv", "duplicate-aware grouped stratified 5-fold (16 classes)")
    write_split("hk", "five16", y16, off["five"], c16, "cv", "official HyperKvasir 5-fold (16 classes)")
    write_split("hk", "two23", y23, off["two"], c23, "two", "official HyperKvasir 2-fold (23 classes)")
    g2 = sgkf(y23, grp, 2)
    write_split("hk", "g2_23", y23, g2, c23, "two", "duplicate-aware grouped stratified 2-fold (23 classes)")
    report["hk_leakage"] = [leakage("five16", off["five"], i, j, y16, "cv"), leakage("g5_16", g5, i, j, y16, "cv"),
                            leakage("two23", off["two"], i, j, y23, "two"), leakage("g2_23", g2, i, j, y23, "two")]



def kc_section(report):
    # ---------------- Kvasir-Capsule labelled
    if os.path.exists(os.path.join(CACHE, "kc_meta.csv")):
        rows = read_rows(os.path.join(CACHE, "kc_meta.csv"))
        n = len(rows)
        name2i = {r["file"]: k for k, r in enumerate(rows)}
        offk = np.full(n, -1)
        lab_off = {}
        for s in (0, 1):
            for r in csv.DictReader(open(os.path.join(RAW, "kvasir_capsule", "official_splits", f"split_{s}.csv"))):
                k = name2i.get(r["filename"])
                if k is not None:
                    offk[k] = s
                    lab_off[k] = r["label"]
        classes = sorted(set(lab_off.values()))  # the 11 classes of the official split files
        y = np.full(n, -1)
        for k, lab in lab_off.items():
            y[k] = classes.index(lab)
        vid = np.array([r["video_id"] for r in rows])
        # capsule frames of different patients look alike (normal small-bowel mucosa), so near-duplicate edges
        # across videos would merge almost all frames into one group; the video (= patient) is the group here
        grp = np.unique(vid, return_inverse=True)[1]
        # rare findings come from 2-6 patients: search random video -> fold assignments (labels and video ids only)
        # for the one that keeps the most classes in both folds, then the largest minimum class share, with each
        # fold holding 40-60 % of the frames
        V = grp.max() + 1
        lab = y >= 0
        Mvc = np.zeros((V, len(classes)))
        np.add.at(Mvc, (grp[lab], y[lab]), 1)
        rng = np.random.default_rng(0)
        best = None
        for t in range(50000):
            a = rng.integers(0, 2, V)
            c0, c1 = Mvc[a == 0].sum(0), Mvc[a == 1].sum(0)
            share = c0.sum() / Mvc.sum()
            if not 0.4 <= share <= 0.6:
                continue
            cover = int(((c0 > 0) & (c1 > 0)).sum())
            mshare = float((np.minimum(c0, c1) / np.maximum(1, c0 + c1)).min())
            key = (cover, round(mshare, 4), -abs(share - 0.5))
            if best is None or key > best[0]:
                best = (key, t, a)
        vg2 = np.where(lab, best[2][grp], -1)
        best = (best[0], best[1])
        report["kc_vg2_selection"] = {"trial": best[1], "classes_in_both_folds": best[0][0], "min_class_share": best[0][1],
                                      "fold0_share": 0.5 - abs(best[0][2])}
        write_split("kc", "vg2", y, vg2, classes, "two", "video-grouped stratified 2-fold (11 classes)")
        write_split("kc", "off2", y, offk, classes, "two", "official Kvasir-Capsule 2-fold")
        sv = [set(vid[offk == s]) for s in (0, 1)]
        shared = sorted(sv[0] & sv[1])
        use = (y >= 0) & (offk >= 0)
        report["kc_official"] = {"videos_fold0": len(sv[0]), "videos_fold1": len(sv[1]), "shared_videos": shared,
                                 "frames_of_shared_videos": int((use & np.isin(vid, shared)).sum()),
                                 "n_frames": int(use.sum()),
                                 "per_fold_classes": {int(f): {classes[c]: int(((offk == f) & (y == c)).sum())
                                                               for c in range(len(classes))} for f in (0, 1)}}
        report["kc_vg2"] = {"per_fold_classes": {int(f): {classes[c]: int(((vg2 == f) & (y == c)).sum())
                                                          for c in range(len(classes))} for f in (0, 1)},
                            "videos": {int(f): len(set(vid[vg2 == f])) for f in (0, 1)}}



def gv_section(report):
    # ---------------- GastroVision
    if os.path.exists(os.path.join(CACHE, "gv_meta.csv")):
        rows = read_rows(os.path.join(CACHE, "gv_meta.csv"))
        n = len(rows)
        name2i = {r["file"]: k for k, r in enumerate(rows)}
        meta = os.path.join(RAW, "gastrovision", "meta")
        offg = np.full(n, -1)
        csv_classes = set()
        for fn, f in (("train.csv", 1), ("validate.csv", 1), ("test.csv", 0)):
            for r in csv.DictReader(open(os.path.join(meta, fn))):
                csv_classes.add(r["Class"])
                k = name2i.get(r["Filename"])
                if k is not None:
                    offg[k] = f
        # the 22 classes of the official split; labels are those of the released folders (55 files differ)
        classes = sorted(csv_classes)
        y = np.array([classes.index(r["finding"]) if r["finding"] in classes else -1 for r in rows])
        i, j, c, h = near_dups("gv")
        grp = groups_from(n, i, j)
        write_split("gv", "g5", y, sgkf(y, grp, 5), classes, "cv", "duplicate-aware grouped stratified 5-fold (22 classes)")
        write_split("gv", "off", y, offg, classes, "cv", "official GastroVision split: fold 0 = test, fold 1 = train+validation")
        report["gv_leakage"] = [leakage("off", offg, i, j, y, "cv")]



def kv2_section(report):
    # ---------------- Kvasir v2
    if os.path.exists(os.path.join(CACHE, "kv2_meta.csv")):
        rows = read_rows(os.path.join(CACHE, "kv2_meta.csv"))
        n = len(rows)
        classes = sorted(set(r["finding"] for r in rows))
        y = np.array([classes.index(r["finding"]) for r in rows])
        i, j, c, h = near_dups("kv2")
        grp = groups_from(n, i, j)
        write_split("kv2", "g5", y, sgkf(y, grp, 5), classes, "cv", "duplicate-aware grouped stratified 5-fold (8 classes)")
        ii, jj, _, _ = near_dups("kv2", "cls")
        report["kv2_vs_hk"] = {"kv2_images_with_hk_duplicate": int(len(np.unique(ii))), "pairs": int(len(ii))}



def ucf_section(report):
    # ---------------- UCF101 (frames)
    if os.path.exists(os.path.join(CACHE, "ucf101_meta.csv")):
        rows = read_rows(os.path.join(CACHE, "ucf101_meta.csv"))
        sp = UCF_SPLITS
        classes = [l.split()[1] for l in open(os.path.join(sp, "classInd.txt")).read().split("\n") if l.strip()]
        test = {os.path.splitext(os.path.basename(l.strip()))[0] for l in open(os.path.join(sp, "testlist01.txt")) if l.strip()}
        # label from the class folder; case-insensitive (file names say "HandStandPushups", classInd "HandstandPushups")
        low = [c.lower() for c in classes]
        y = np.array([low.index(os.path.basename(os.path.dirname(r["src"])).lower()) for r in rows])
        fold = np.array([0 if r["video_id"] in test else 1 for r in rows])
        write_split("ucf", "s1", y, fold, classes, "cv", "official UCF101 split 1: fold 0 = test clips, fold 1 = training clips",
                    {"clip_aggregation": True})



def save_atomic(path, arr):
    """np.save to a temporary file and rename, so that running jobs never read a half-written mask."""
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def pool_section(report):
    # ---------------- pool keep-masks
    lab = [s for s in ("cls", "kc", "gv", "kv2") if os.path.exists(os.path.join(CACHE, f"{s}_emb.npy"))]
    pool_rm = {}
    only = os.environ.get("POOL_STEMS", "").split(",") if os.environ.get("POOL_STEMS") else None
    old = report.get("pool_filter", {})
    for stem in ("ssl", "hk_video", "kc_video", "ucf101"):
        if only and stem not in only:
            if stem in old:
                pool_rm[stem] = old[stem]
            continue
        if not os.path.exists(os.path.join(CACHE, f"{stem}_emb.npy")):
            continue
        hz = hashes(stem)
        keep = (hz["brightness"] >= DARK) & (hz["sharpness"] >= BLUR)
        n_q = int((~keep).sum())
        dup = np.zeros(len(keep), bool)
        if stem != "ucf101":
            for L in lab:
                dup |= scan(stem, L, "any")
        else:
            r = read_rows(os.path.join(CACHE, "ucf101_meta.csv"))
            sp = UCF_SPLITS
            test = {os.path.splitext(os.path.basename(l.strip()))[0] for l in open(os.path.join(sp, "testlist01.txt")) if l.strip()}
            dup = np.array([x["video_id"] in test for x in r])
        keep &= ~dup
        pool_rm[stem] = {"n": int(len(keep)), "low_quality": n_q, "dup_or_test": int(dup.sum()), "kept": int(keep.sum())}
        save_atomic(os.path.join(SPLITS, f"keep_{stem}.npy"), keep)
    for pool, srcs in POOLS.items():
        parts = [os.path.join(SPLITS, f"keep_{s}.npy") for s, _ in srcs]
        if all(os.path.exists(p) for p in parts):
            save_atomic(os.path.join(SPLITS, f"pool_{pool}_keep.npy"), np.concatenate([np.load(p) for p in parts]))
    report["pool_filter"] = pool_rm
    report["thresholds"] = {"cos": COS, "ham": HAM, "cos_hash": COS_HASH, "dark": DARK, "blur": BLUR}


if __name__ == "__main__":
    main()
