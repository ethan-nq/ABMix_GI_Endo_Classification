"""Analysis of the saved test predictions and features; writes small JSON files to
runs/analysis/ that src/eval/aggregate.py turns into tables.
  mcnemar.json    pooled McNemar tests (all 5 test folds) between pairs of fine-tuned models
  confusion.json  summed confusion matrices of selected models
  tsne.json       2-D t-SNE of frozen features (probe) of selected encoders
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.data import load_split  # noqa: E402
from common.utils import RUNS  # noqa: E402

OUT = os.path.join(RUNS, "analysis")


def preds(tag):
    ys, ps, ids = [], [], []
    labels, _, _, _ = load_split(16, "five")
    for k in range(5):
        d = os.path.join(RUNS, "cls", f"{tag}_f{k}")
        if not os.path.exists(os.path.join(d, "test_prob.npy")):
            return None
        idx = np.load(os.path.join(d, "test_idx.npy"))
        ps.append(np.load(os.path.join(d, "test_prob.npy")).argmax(1))
        ys.append(labels[idx])
        ids.append(idx)
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(ps)


def mcnemar(a, b):
    ia, ya, pa = a
    ib, yb, pb = b
    oa, ob = np.argsort(ia), np.argsort(ib)
    assert np.array_equal(ia[oa], ib[ob])
    ca, cb = pa[oa] == ya[oa], pb[ob] == yb[ob]
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only": n01, "b_only": n10, "p": float(p), "acc_a": float(ca.mean()), "acc_b": float(cb.mean())}


def main():
    os.makedirs(OUT, exist_ok=True)
    tags = sorted({os.path.basename(p)[:-3] for p in glob.glob(os.path.join(RUNS, "cls", "c16f_*_f0"))})
    P = {t: preds(t) for t in tags}
    P = {t: v for t, v in P.items() if v is not None}
    ref = "c16f_ours_babmix"
    res = {}
    if ref in P:
        for t in P:
            if t != ref:
                res[t] = mcnemar(P[ref], P[t])
    json.dump(res, open(os.path.join(OUT, "mcnemar.json"), "w"), indent=1)
    _, classes, _, _ = load_split(16, "five")
    conf = {}
    for t in ("c16f_ours_babmix", "c16f_in_babmix", "c16f_intra_babmix"):
        if t in P:
            _, y, p = P[t]
            m = np.zeros((len(classes), len(classes)), int)
            np.add.at(m, (y, p), 1)
            conf[t] = m.tolist()
    json.dump({"classes": classes, "conf": conf}, open(os.path.join(OUT, "confusion.json"), "w"))
    from sklearn.manifold import TSNE
    labels, _, _, keep = load_split(16, "five")
    ts = {}
    for n in ("imagenet", "intra", "byol", "ours"):
        f = os.path.join(RUNS, "probe", n, "feats.npy")
        if not os.path.exists(f):
            continue
        x = np.load(f).astype(np.float32)
        idx = np.load(os.path.join(RUNS, "probe", n, "idx.npy"))
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        e = TSNE(2, perplexity=40, init="pca", random_state=0, metric="cosine").fit_transform(x)
        ts[n] = {"xy": np.round(e, 2).tolist(), "y": labels[idx].tolist()}
        print("tsne", n, flush=True)
    json.dump({"classes": classes, "emb": ts}, open(os.path.join(OUT, "tsne.json"), "w"))
    print("analysis done")


if __name__ == "__main__":
    main()
