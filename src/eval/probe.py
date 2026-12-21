"""Frozen-feature evaluation of an encoder (ImageNet or SSL checkpoint) on one or more labelled splits.

--data hk/g5_16,kc/vg2,gv/g5,kv2/g5,ucf/s1 ; reports per dataset, per fold and on average:
  k-NN (k=20, cosine, temperature-weighted votes) accuracy / macro-F1
  linear probe (multinomial logistic regression on standardised features) accuracy / macro-F1
Feature diagnostics on the whole labelled set (no labels used except where stated):
  effective rank   exp(H(sigma / sum sigma)) of the centred feature matrix (dimensional collapse)
  alignment        E ||f(x') - f(x'')||^2 over two augmented views (normalised features)
  uniformity       log E exp(-2 ||f_i - f_j||^2)
  silhouette       cosine silhouette w.r.t. the classes (label-aware separability)
(diagnostics on the first dataset of --data only). UCF101 is scored per frame here.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, silhouette_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import gpu_aug as A  # noqa: E402
from common.registry import load_split, train_test  # noqa: E402
from common.models import build_encoder, global_pool, load_encoder_from_ssl  # noqa: E402
from common.utils import RUNS, save_json, seed_all  # noqa: E402


@torch.no_grad()
def features(enc, arr, idx, res, aug=False):
    out = []
    for i in range(0, len(idx), 256):
        x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[idx[i:i + 256]])).cuda())
        if aug:
            x = A.ssl_view(x, res)
        else:
            x = A.normalize(F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(global_pool(enc(x.contiguous(memory_format=torch.channels_last))).float())
    return torch.cat(out)


def knn(ftr, ytr, fte, nc, k=20, T=0.07):
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    w, nn_idx = (fte @ ftr.T).topk(k, dim=1)
    votes = torch.zeros(len(fte), nc, device=fte.device)
    votes.scatter_add_(1, ytr[nn_idx], (w / T).exp())
    return votes.argmax(1)


def logreg(ftr, ytr, fte, nc, wd=1e-3, epochs=100):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    W = torch.nn.Linear(ftr.shape[1], nc).cuda()
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    n = len(ftr)
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(epochs):
        perm = torch.randperm(n, device="cuda", generator=g)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            loss = F.cross_entropy(W(ftr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return W(fte).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="dte")
    ap.add_argument("--init", default="imagenet", help="imagenet | scratch | path to SSL checkpoint")
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--save_feats", type=int, default=0)
    ap.add_argument("--data", default="hk/g5_16")
    a = ap.parse_args()
    seed_all(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    enc = build_encoder(a.backbone, pretrained=(a.init == "imagenet"), img_size=a.res).cuda().eval()
    if a.init not in ("imagenet", "scratch"):
        print(load_encoder_from_ssl(enc, a.init))
    enc = enc.to(memory_format=torch.channels_last)
    res = {}
    first = None
    for spec in a.data.split(","):
        ds, split = spec.split("/")
        arr, labels, fold, classes, info, _ = load_split(ds, split)
        idx = np.where((labels >= 0) & (fold >= 0))[0]
        f = features(enc, arr, idx, a.res)
        y = torch.as_tensor(labels[idx], device="cuda")
        nc = len(classes)
        folds = sorted(set(fold[idx].tolist()))
        r = {"folds": []}
        for k in folds:
            tr_i, te_i = train_test(labels[idx], fold[idx], k, info["scheme"])
            tr, te = torch.as_tensor(tr_i, device="cuda"), torch.as_tensor(te_i, device="cuda")
            pk = knn(f[tr], y[tr], f[te], nc)
            pl = logreg(f[tr], y[tr], f[te], nc)
            yt = y[te].cpu().numpy()
            r["folds"].append({
                "knn_acc": float((pk == y[te]).float().mean()), "knn_f1": f1_score(yt, pk.cpu().numpy(), average="macro"),
                "lin_acc": float((pl == y[te]).float().mean()), "lin_f1": f1_score(yt, pl.cpu().numpy(), average="macro")})
        for key in r["folds"][0]:
            v = [q[key] for q in r["folds"]]
            r[key] = float(np.mean(v))
            r[key + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        res[spec] = r
        print(spec, {k_: round(v_, 4) for k_, v_ in r.items() if k_ != "folds"}, flush=True)
        if first is None:
            first = (arr, idx, f, labels)
    arr, idx, f, labels = first
    # diagnostics
    fc = f - f.mean(0)
    s = torch.linalg.svdvals(fc)
    p = s / s.sum()
    res["eff_rank"] = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
    fa, fb = features(enc, arr, idx, a.res, aug=True), features(enc, arr, idx, a.res, aug=True)
    fa, fb = F.normalize(fa, dim=1), F.normalize(fb, dim=1)
    res["alignment"] = float((fa - fb).pow(2).sum(1).mean())
    sub = F.normalize(f, dim=1)[torch.randperm(len(f), device="cuda")[:4000]]
    res["diag_data"] = a.data.split(",")[0]
    res["uniformity"] = float(torch.log(torch.exp(-2 * torch.cdist(sub, sub).pow(2)).mean()))
    fn = F.normalize(f, dim=1).cpu().numpy()
    res["silhouette"] = float(silhouette_score(fn, labels[idx], metric="cosine", sample_size=5000, random_state=0))
    out = os.path.join(RUNS, "probe", a.name[3:] if a.name.startswith("pr_") else a.name)
    os.makedirs(out, exist_ok=True)
    save_json(res, os.path.join(out, "result.json"))
    if a.save_feats:
        np.save(os.path.join(out, "feats.npy"), f.cpu().numpy().astype(np.float16))
        np.save(os.path.join(out, "idx.npy"), idx)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
