"""Fine-tuning / linear probing on the labelled sets of the study (common/registry.py).

--data <ds>/<split>, e.g. hk/g5_16, kc/vg2, gv/g5, kv2/g5, ucf/s1. Split scheme "cv": test on fold k, train on
the others; scheme "two": train on fold k, test on the other. No model selection on the test fold: the final
epoch is always reported. UCF101: frame predictions are averaged per clip and clips are scored.
Mixing: none | mixup | babmix (Balanced Adaptive Mixup: partner from a class-balanced sampler,
mixing strength following the easy-to-hard curriculum of ABMix).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from torch.utils.data import RandomSampler, WeightedRandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import gpu_aug as A  # noqa: E402
from common.data import BatchMemmap, make_loader  # noqa: E402
from common.registry import load_split, train_test  # noqa: E402
from common.models import BASELINES, Classifier, TimmClassifier, build_encoder, load_encoder_from_ssl  # noqa: E402
from common.utils import RUNS, cosine, param_groups_wd, save_json, seed_all  # noqa: E402

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", default="dte", help="dte | single_scale | one of models.BASELINES")
    p.add_argument("--head", default="gap", choices=["gap", "attn"])
    p.add_argument("--data", default="hk/g5_16", help="<dataset>/<split> of common/registry.py")
    p.add_argument("--imbalance", type=float, default=0, help="if > 0: subsample the training fold to this imbalance ratio")
    p.add_argument("--init", default="imagenet", help="imagenet | scratch | path/to/ssl.pth")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--layer_decay", type=float, default=0.75)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=2)
    p.add_argument("--res", type=int, default=224)
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--mix", default="babmix", choices=["none", "mixup", "babmix"])
    p.add_argument("--mix_p", type=float, default=0.8, help="probability a batch is mixed")
    p.add_argument("--bal_gamma", type=float, default=0.5, help="partner sampling weight ~ n_c^-gamma")
    p.add_argument("--adaptive", type=int, default=1)
    p.add_argument("--p_cutmix", type=float, default=0.5)
    p.add_argument("--label_frac", type=float, default=1.0)
    p.add_argument("--min_iters", type=int, default=20, help="minimum mini-batches per epoch (small label subsets)")
    p.add_argument("--linear", type=int, default=0, help="linear probe on frozen features")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_model", type=int, default=0)
    p.add_argument("--save_feats", type=int, default=0, help="store test-fold features (t-SNE, diagnostics)")
    return p.parse_args()


def lr_scale_fn(backbone, decay, n_layers=5):
    """Layer-wise lr decay over the encoder's stem + 4 stages; heads get scale 1."""
    def fn(name):
        if not name.startswith("encoder."):
            return 1.0
        for i, key in enumerate(["stem", "stages_0", "stages_1", "stages_2", "stages_3"] if backbone in ("coatnet0", "dte") else []):
            if f".{key}." in name or name.startswith(f"encoder.body.{key}"):
                return decay ** (n_layers - i)
        for i, key in enumerate(["layer1", "layer2", "layer3", "layer4"]):
            if f".{key}." in name:
                return decay ** (n_layers - 1 - i)
        if "stages." in name or "stages_" in name or "layers" in name or "blocks." in name:
            import re
            m = re.search(r"(?:stages[._]|layers[._]|blocks[._])(\d+)", name)
            if m:
                return decay ** max(0, n_layers - 1 - int(m.group(1)))
        return decay ** n_layers
    return fn


def metrics(y, pred, prob, n_classes, minority=None):
    out = {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
        "macro_p": precision_score(y, pred, average="macro", labels=range(n_classes), zero_division=0),
        "macro_r": recall_score(y, pred, average="macro", labels=range(n_classes), zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", labels=range(n_classes), zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "weighted_p": precision_score(y, pred, average="weighted", zero_division=0),
        "weighted_r": recall_score(y, pred, average="weighted", zero_division=0),
        "micro_f1": f1_score(y, pred, average="micro"),
        "mcc": matthews_corrcoef(y, pred),
    }
    # macro specificity
    spec = []
    for c in range(n_classes):
        tn = np.sum((y != c) & (pred != c))
        fp = np.sum((y != c) & (pred == c))
        spec.append(tn / max(1, tn + fp))
    out["macro_spec"] = float(np.mean(spec))
    sup = np.bincount(y, minlength=n_classes)
    out["weighted_spec"] = float(np.sum(np.array(spec) * sup) / sup.sum())
    out["per_class_f1"] = f1_score(y, pred, average=None, labels=range(n_classes), zero_division=0).tolist()
    out["per_class_p"] = precision_score(y, pred, average=None, labels=range(n_classes), zero_division=0).tolist()
    out["per_class_r"] = recall_score(y, pred, average=None, labels=range(n_classes), zero_division=0).tolist()
    present = np.unique(y)
    if prob is not None and len(present) > 1:
        P = prob[:, present] / np.clip(prob[:, present].sum(1, keepdims=True), 1e-12, None)
        Y = (y[:, None] == present[None]).astype(int)
        out["macro_auroc"] = roc_auc_score(Y, P, average="macro")
        out["macro_auprc"] = average_precision_score(Y, P, average="macro")
    if minority is not None and len(minority):
        r = np.array(out["per_class_r"])
        m = [c for c in minority if c in present]
        out["minority_recall"] = float(r[m].mean()) if m else float("nan")
        out["minority_f1"] = float(np.array(out["per_class_f1"])[m].mean()) if m else float("nan")
    return {k: (v if isinstance(v, list) else float(v)) for k, v in out.items()}


@torch.no_grad()
def predict(model, arr, idx, res, bs=256):
    model.eval()
    probs = []
    for i in range(0, len(idx), bs):
        rows = idx[i:i + bs]
        x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[np.sort(rows)])).cuda())
        x = A.normalize(F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(x) + model(torch.flip(x, dims=[3]))  # light h-flip TTA
        p = F.softmax(lo.float(), 1)
        order = np.argsort(np.argsort(rows))  # undo the sort
        probs.append(p[torch.as_tensor(order, device=p.device)])
    return torch.cat(probs).cpu().numpy()


@torch.no_grad()
def extract(model, arr, idx, res, bs=256):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        rows = idx[i:i + bs]
        x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[rows])).cuda())
        x = A.normalize(F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.forward_features(x).float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


def main():
    args = get_args()
    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    out = os.path.join(RUNS, "cls", args.name)
    os.makedirs(out, exist_ok=True)

    ds_name, split = args.data.split("/")
    arr, labels, fold, classes, info, meta = load_split(ds_name, split)
    nc = len(classes)
    tr_idx, te_idx = train_test(labels, fold, args.fold, info["scheme"])
    if args.imbalance > 0:  # long-tailed training fold: n_c = n_max * IR^(-rank/(C-1)), classes ranked by a fixed shuffle
        g = np.random.RandomState(1234)
        order = g.permutation(nc)
        n_max = min(np.bincount(labels[tr_idx], minlength=nc))
        sub = []
        for rank, c in enumerate(order):
            ic = tr_idx[labels[tr_idx] == c]
            g.shuffle(ic)
            sub.append(ic[:max(1, int(round(n_max * args.imbalance ** (-rank / max(1, nc - 1)))))])
        tr_idx = np.sort(np.concatenate(sub))
    if args.label_frac < 1:  # stratified label subset (at least one image per class)
        g = np.random.RandomState(args.seed)
        sub = []
        for c in range(nc):
            ic = tr_idx[labels[tr_idx] == c]
            g.shuffle(ic)
            sub.append(ic[:max(1, int(round(len(ic) * args.label_frac)))])
        tr_idx = np.sort(np.concatenate(sub))
    # minority classes: the smallest third of the classes by training frequency
    cnt = np.bincount(labels[tr_idx], minlength=nc)
    minority = [int(c) for c in np.argsort(cnt, kind="stable")[:max(1, nc // 3)]]
    args.minority = minority
    clips = np.array([r.get("video_id", "") for r in meta]) if info.get("clip_aggregation") else None
    y_all = torch.as_tensor(labels)

    if args.backbone in BASELINES:
        model = TimmClassifier(args.backbone, nc, pretrained=(args.init == "imagenet"), drop_path=args.drop_path)
    else:
        enc = build_encoder(args.backbone, pretrained=(args.init == "imagenet"), img_size=args.res,
                            drop_path=0.0 if args.linear else args.drop_path)
        if args.init not in ("imagenet", "scratch"):
            msg = load_encoder_from_ssl(enc, args.init)
            print("loaded SSL encoder:", msg)
        model = Classifier(enc, nc, head=args.head)
    model = model.cuda().to(memory_format=torch.channels_last)

    save_json(vars(args), os.path.join(out, "args.json"))
    t_start = time.time()
    if args.linear:
        prob = linear_probe(model, arr, tr_idx, te_idx, labels, nc, args)
    else:
        prob = finetune(model, arr, tr_idx, te_idx, labels, y_all, nc, args)
    y_te = labels[te_idx]
    res = {}
    if clips is not None:  # frame -> clip
        res["frame_acc"] = float((prob.argmax(1) == y_te).mean())
        cl = clips[te_idx]
        uniq, inv = np.unique(cl, return_inverse=True)
        P = np.zeros((len(uniq), nc))
        np.add.at(P, inv, prob)
        P /= np.bincount(inv)[:, None]
        Y = np.zeros(len(uniq), int)
        Y[inv] = y_te
        prob, y_te = P, Y
        res["n_test_clips"] = int(len(uniq))
    res.update(metrics(y_te, prob.argmax(1), prob, nc, minority))
    res["minority_classes"] = minority
    out_dir = os.path.join(RUNS, "cls", args.name)
    np.save(os.path.join(out_dir, "test_prob.npy"), prob.astype(np.float32))
    np.save(os.path.join(out_dir, "test_y.npy"), y_te)
    res.update(train_min=round((time.time() - t_start) / 60, 2), n_train=int(len(tr_idx)), n_test=int(len(te_idx)),
               classes=classes)
    save_json(res, os.path.join(out, "result.json"))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))
    if args.save_model:
        torch.save(model.state_dict(), os.path.join(out, "model.pth"))


def linear_probe(model, arr, tr_idx, te_idx, labels, nc, args):
    @torch.no_grad()
    def feats(idx):
        model.eval()
        fs = []
        for i in range(0, len(idx), 256):
            rows = idx[i:i + 256]
            x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[rows])).cuda())
            x = A.normalize(F.interpolate(x, size=(args.res, args.res), mode="bilinear", antialias=True, align_corners=False))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fs.append(model.forward_features(x).float())
        return torch.cat(fs)
    ftr, fte = feats(tr_idx), feats(te_idx)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    ytr = torch.as_tensor(labels[tr_idx], device="cuda")
    best = None
    # small wd sweep on a held-out 20% of the training fold (never the test fold)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(tr_idx), generator=g)
    nv = len(perm) // 5
    vi, ti = perm[:nv].cuda(), perm[nv:].cuda()
    for wd in [1e-4, 1e-3, 1e-2]:
        W = train_logreg(ftr[ti], ytr[ti], nc, wd)
        acc = (W(ftr[vi]).argmax(1) == ytr[vi]).float().mean().item()
        if best is None or acc > best[0]:
            best = (acc, wd)
    W = train_logreg(ftr, ytr, nc, best[1])
    with torch.no_grad():
        prob = F.softmax(W(fte), 1).cpu().numpy()
    print("linear probe wd", best[1])
    return prob


def train_logreg(x, y, nc, wd, epochs=300):
    W = torch.nn.Linear(x.shape[1], nc).cuda()
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    for e in range(epochs):
        perm = torch.randperm(len(x), device=x.device)
        for i in range(0, len(x), 1024):
            b = perm[i:i + 1024]
            loss = F.cross_entropy(W(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W


def finetune(model, arr, tr_idx, te_idx, labels, y_all, nc, args):
    ds = BatchMemmap([arr], index=tr_idx, extras={"y": labels})
    # small label subsets: draw with replacement so that every epoch has at least min_iters mini-batches
    n_epoch = max(len(tr_idx), args.min_iters * args.bs)
    sampler = None if n_epoch == len(tr_idx) else RandomSampler(range(len(ds)), replacement=True, num_samples=n_epoch)
    loader = make_loader(ds, args.bs, train=True, workers=args.workers, seed=args.seed, sampler=sampler)
    # class-balanced partner loader (Balanced-MixUp style)
    counts = np.bincount(labels[tr_idx], minlength=nc).astype(float)
    w = (counts[labels[tr_idx]] ** (-args.bal_gamma))
    bal_sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=n_epoch, replacement=True)
    bal_loader = make_loader(BatchMemmap([arr], index=tr_idx, extras={"y": labels}), args.bs, train=True,
                             workers=max(2, args.workers // 2), sampler=bal_sampler)
    steps = len(loader) * args.epochs
    groups = param_groups_wd(model, args.wd, lr_scale_fn(args.backbone, args.layer_decay))
    opt = torch.optim.AdamW(groups, lr=args.lr)
    sched = A.AdaptiveRatio(1.0, 0.1, 0.5, 0.5, bool(args.adaptive))
    step = 0
    log = open(os.path.join(RUNS, "cls", args.name, "log.jsonl"), "w")
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        tot = 0.0
        bal_iter = iter(bal_loader)
        for (xb, ex) in loader:
            lr = cosine(args.lr, 1e-6, step, steps, int(args.warmup * len(loader)))
            for g_ in opt.param_groups:
                g_["lr"] = lr * g_["lr_scale"]
            x = A.to_float(xb[0].cuda(non_blocking=True))
            y = F.one_hot(ex["y"].cuda(), nc).float()
            x = A.normalize(A.color_jitter(A.geometric(x, out=args.res, scale=(0.35, 1.0), rot=30)))
            b = x.shape[0]
            if args.mix != "none" and np.random.rand() < args.mix_p:
                if args.mix == "babmix":
                    try:
                        (xp, exp_) = next(bal_iter)
                    except StopIteration:
                        bal_iter = iter(bal_loader)
                        (xp, exp_) = next(bal_iter)
                    xp = A.normalize(A.color_jitter(A.geometric(A.to_float(xp[0].cuda(non_blocking=True)), out=args.res,
                                                                scale=(0.35, 1.0), rot=30)))[:b]
                    yp = F.one_hot(exp_["y"].cuda(), nc).float()[:b]
                    ratio = sched.sample(b, step / steps, "cuda")
                    M, lam, _ = A.mixing_maps(b, args.res, args.res, ratio, args.p_cutmix, "cuda")
                    x = M * x + (1 - M) * xp
                    y = lam[:, None] * y + (1 - lam[:, None]) * yp
                else:  # plain mixup with a random in-batch partner
                    lam_s = float(np.random.beta(0.4, 0.4))
                    perm = torch.randperm(b, device="cuda")
                    x = lam_s * x + (1 - lam_s) * x[perm]
                    y = lam_s * y + (1 - lam_s) * y[perm]
            y = y * (1 - args.smoothing) + args.smoothing / nc
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = torch.sum(-y * F.log_softmax(logits.float(), 1), 1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            step += 1
        log.write(json.dumps({"epoch": ep, "loss": tot / len(loader), "lr": lr, "sec": time.time() - t0}) + "\n")
        log.flush()
        print(f"ep {ep} loss {tot / len(loader):.4f} {time.time() - t0:.1f}s", flush=True)
    prob = predict(model, arr, te_idx, args.res)
    if args.save_feats:
        np.save(os.path.join(RUNS, "cls", args.name, "test_feat.npy"), extract(model, arr, te_idx, args.res))
    return prob


if __name__ == "__main__":
    main()
