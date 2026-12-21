"""Self-supervised pre-training for the IMAVIS study (single GPU per run).

Objectives (same encoder, data pool, augmentation, initialisation and sample budget for all):
  simsiam   SimSiam (stop-gradient, no target network)
  byol      BYOL (EMA target network)
  simclr    SimCLR (NT-Xent, in-batch negatives)
  mocov3    MoCo v3 (EMA target, InfoNCE between prediction and target)
  dino      DINO (EMA teacher, centred/sharpened prototype distributions; two global views)
  abmix     ABMix (ours): BYOL-type teacher-student with
              cross-frame pairs   view 2 comes from a nearby frame of the same video (|gap| <= G(t), G grows
                                  with training, the adaptive temporal curriculum); a pair is kept only if,
                                  in the teacher's batch-centred encoder features, the neighbour is among
                                  the closest --gate_q fraction of the batch's second views to its anchor
                                  (semantic gate, scale-free); otherwise it falls back to the anchor frame;
              adaptive mixing     view 2 is mixed with a partner image, partner share r = min(r0, rho(t));
                                  the mixed view predicts the lambda-weighted targets of both sources;
              balanced sampling   anchors and partners are drawn with probability ~ (n_c + eps)^-gamma over
                                  the clusters of an online spherical k-means on teacher embeddings (no labels).
Every component is a flag, so each ablation is one run; --cross_frame 0 --mix none --bal_anchor 0 is BYOL.

Compact model (--kd_teacher): the target network is a frozen, larger encoder pre-trained with the same objective
(e.g. ABMix on DTE v2) instead of the EMA copy of the student; pairs, gate, balanced sampling and adaptive mixing
are unchanged, so a small student (e.g. DTE-N) learns the large model's ABMix targets.
"""
import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import gpu_aug as A  # noqa: E402
from common.models import SiamNet  # noqa: E402
from common.registry import Pool, load_split, train_test  # noqa: E402
from common.utils import RUNS, Logger, cosine, ema_update, param_groups_wd, save_json, seed_all  # noqa: E402

PRESETS = {
    "simsiam": dict(ema=0, mix="none", cross_frame=0, bal_anchor=0),
    "byol": dict(ema=1, mix="none", cross_frame=0, bal_anchor=0),
    "simclr": dict(ema=0, mix="none", cross_frame=0, bal_anchor=0),
    "mocov3": dict(ema=1, mix="none", cross_frame=0, bal_anchor=0),
    "dino": dict(ema=1, mix="none", cross_frame=0, bal_anchor=0),
    "intramix": dict(ema=0, mix="intra", cross_frame=0, bal_anchor=0),   # SimSiam + intra-image Mixup
    "abmix": dict(ema=1, mix="both", cross_frame=1, bal_anchor=1),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--method", default="abmix", choices=list(PRESETS))
    p.add_argument("--pool", default="hk")
    p.add_argument("--monitor", default="hk/g5_16", help="labelled set/split for the k-NN monitor (training part only)")
    p.add_argument("--backbone", default="dte")
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--samples_per_epoch", type=int, default=64000)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--res", type=int, default=224)
    p.add_argument("--lr", type=float, default=0.05, help="SGD lr for batch 256 (simclr/mocov3/dino: AdamW-free SGD too)")
    p.add_argument("--enc_lr_scale", type=float, default=-1, help="-1: 0.4 if pretrained else 1.0")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=2)
    p.add_argument("--clip", type=float, default=3.0)
    p.add_argument("--ema_m", type=float, default=0.99)
    p.add_argument("--head_warm", type=float, default=1.0, help="epochs with a frozen encoder (heads warm up first)")
    p.add_argument("--freeze_bn", type=int, default=-1, help="-1: yes iff pretrained")
    # components (None -> preset of --method)
    p.add_argument("--ema", type=int, default=None)
    p.add_argument("--mix", default=None, choices=["none", "intra", "mixup", "cutmix", "both", "manifold"])
    p.add_argument("--cross_frame", type=int, default=None)
    p.add_argument("--pair", default="window", choices=["window", "video", "any", "cluster"],
                   help="cross-frame partner: temporal window (ours) | any frame of the same video | any pool image | same pseudo-cluster")
    p.add_argument("--gap_min", type=float, default=0.4, help="seconds (3 fps: about one frame)")
    p.add_argument("--gap_max", type=float, default=2.0, help="seconds")
    p.add_argument("--gap_curriculum", default="up", choices=["up", "fixed"])
    p.add_argument("--gate_q", type=float, default=0.05, help="semantic gate: neighbour must rank in the top q of the batch for its anchor (<=0: off)")
    p.add_argument("--ratio", default="curriculum", choices=["curriculum", "fixed", "beta", "sim"],
                   help="partner share: curriculum (ours) | fixed --fixed_r | unclipped Beta(alpha) | similarity-scaled")
    p.add_argument("--fixed_r", type=float, default=0.5)
    p.add_argument("--curriculum", default="up", choices=["up", "down", "fixed"])
    p.add_argument("--balanced", type=int, default=1, help="cluster-balanced partners")
    p.add_argument("--bal_anchor", type=int, default=None, help="cluster-balanced anchors")
    p.add_argument("--bal_gamma", type=float, default=0.5)
    p.add_argument("--bal_clip", type=float, default=10.0, help="max ratio of a sampling weight to the mean weight")
    p.add_argument("--n_clusters", type=int, default=128)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--rho_min", type=float, default=0.1)
    p.add_argument("--rho_max", type=float, default=0.5)
    p.add_argument("--rho_ramp", type=float, default=0.5)
    p.add_argument("--p_cutmix", type=float, default=0.5)
    # contrastive / DINO
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--dino_k", type=int, default=8192)
    # misc
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--loader", default="threads", choices=["threads", "workers"],
                   help="threads: reusable pinned buffers (default); workers: torch DataLoader processes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kd_teacher", default="", help="frozen target network checkpoint (final.pth of another run)")
    p.add_argument("--kd_backbone", default="dte")
    a = p.parse_args()
    for k, v in PRESETS[a.method].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.freeze_bn < 0:
        a.freeze_bn = int(bool(a.pretrained))
    if a.enc_lr_scale < 0:
        a.enc_lr_scale = 0.4 if a.pretrained else 1.0
    if not a.pretrained and a.head_warm == 1.0:
        a.head_warm = 0.0
    return a


# ---------------------------------------------------------------------------------------------
class EpochBatches(Dataset):
    """Item i = the i-th mini-batch of the epoch: (anchor frames, second-view frames) as uint8."""

    def __init__(self, pool, anchors, seconds):
        self.pool, self.anchors, self.seconds = pool, anchors, seconds

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        a, s = self.anchors[i], self.seconds[i]
        xa = self.pool.read(a)
        xs = xa if np.array_equal(a, s) else self.pool.read(s)
        return torch.from_numpy(xa), torch.from_numpy(xs), torch.from_numpy(a), torch.from_numpy(s)


class Prefetcher:
    """Same batches as EpochBatches, read by threads into a ring of reusable pinned buffers.

    Worker processes hand every batch to the main process through freshly allocated shared memory; on a host
    under memory pressure each of these allocations stalls in page reclaim, which starved the GPU. Reading the
    memory-mapped pool into buffers that are allocated once avoids new allocations per batch.
    """

    _buffers = {}
    _local = __import__("threading").local()

    def __init__(self, pool, anchors, seconds, threads=8, slots=8):
        from concurrent.futures import ThreadPoolExecutor
        self.pool, self.A, self.S = pool, anchors, seconds
        shape = (anchors.shape[1],) + pool.arrays[0].shape[1:]
        key = (shape, slots)
        if key not in Prefetcher._buffers:  # allocated once per process, reused every epoch

            def buf():
                t = torch.empty(shape, dtype=torch.uint8)
                return t.pin_memory() if torch.cuda.is_available() else t

            Prefetcher._buffers[key] = [(buf(), buf()) for _ in range(slots)]
        self.slots = Prefetcher._buffers[key]
        self.ex = ThreadPoolExecutor(threads)

    def _read(self, gidx, out):
        tl = Prefetcher._local
        if getattr(tl, "scratch", None) is None or tl.scratch.shape != out.shape:
            tl.scratch = np.empty_like(out)  # per-thread gather buffer, allocated once
        src = np.searchsorted(np.asarray(self.pool.offsets), gidx, side="right") - 1
        for s_ in np.unique(src):
            m = np.where(src == s_)[0]
            rows = gidx[m] - self.pool.offsets[s_]
            o = np.argsort(rows)
            tmp = tl.scratch[:len(m)]
            np.take(self.pool.arrays[s_], rows[o], axis=0, out=tmp)
            out[m[o]] = tmp

    def _job(self, i, k):
        xa, xs = self.slots[k]
        self._read(self.A[i], xa.numpy())
        same = np.array_equal(self.A[i], self.S[i])
        if not same:
            self._read(self.S[i], xs.numpy())
        return same

    def __len__(self):
        return len(self.A)

    def __iter__(self):
        n, ns = len(self.A), len(self.slots)
        futs = {i: self.ex.submit(self._job, i, i % ns) for i in range(min(ns, n))}
        for i in range(n):
            same = futs.pop(i).result()
            xa, xs = self.slots[i % ns]
            yield xa, (xa if same else xs), torch.from_numpy(self.A[i]), torch.from_numpy(self.S[i])
            # the consumer has finished iteration i (its loss.item() synchronises), so slot i can be refilled
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
            if i + ns < n:
                futs[i + ns] = self.ex.submit(self._job, i + ns, i % ns)
        self.ex.shutdown(wait=True)


def set_train(net, freeze_bn):
    net.train()
    if freeze_bn:
        for m in net.encoder.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def ncos(p, z):
    return 1 - F.cosine_similarity(p.float(), z.float().detach(), dim=-1)


def info_nce(q, k, temp):
    """q (B,D) against keys k (B,D); positives on the diagonal."""
    q, k = F.normalize(q.float(), dim=1), F.normalize(k.float(), dim=1)
    logits = q @ k.T / temp
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


def nt_xent(z1, z2, temp):
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    b = z1.shape[0]
    sim = z @ z.T / temp
    sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z.device)
    return F.cross_entropy(sim, tgt)


class DinoHead(nn.Module):
    def __init__(self, d_in, k, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, k, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1)
        self.last.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        return self.last(F.normalize(self.mlp(x), dim=-1))


class OnlineCodebook:
    """Spherical online k-means over teacher embeddings; tracks cluster frequencies for balancing."""

    def __init__(self, k, dim, device, m=0.99):
        self.C = F.normalize(torch.randn(k, dim, device=device), dim=1)
        self.hist = torch.full((k,), 1.0 / k, device=device)
        self.k, self.m = k, m

    @torch.no_grad()
    def assign(self, z):
        return (F.normalize(z.float(), dim=1) @ self.C.T).argmax(1)

    @torch.no_grad()
    def update(self, z, a, step):
        z = F.normalize(z.float(), dim=1)
        sums = torch.zeros_like(self.C).index_add_(0, a, z)
        cnt = torch.bincount(a, minlength=self.k).float()
        hit = cnt > 0
        self.C[hit] = F.normalize(self.m * self.C[hit] + (1 - self.m) * sums[hit] / cnt[hit, None], dim=1)
        self.hist.mul_(self.m).add_(cnt / cnt.sum(), alpha=1 - self.m)
        if step % 200 == 0:  # re-seed dead clusters from the current batch
            dead = torch.where(self.hist < 1.0 / (20 * self.k))[0]
            if len(dead):
                self.C[dead] = z[torch.randint(0, z.shape[0], (len(dead),), device=z.device)]
                self.hist[dead] = 1.0 / self.k

    def entropy(self):
        h = self.hist / self.hist.sum()
        return float(-(h * h.clamp_min(1e-12).log()).sum() / math.log(self.k))


def ramp(prog, lo, hi, frac, direction="up"):
    if direction == "fixed":
        return hi
    t = min(1.0, prog / max(frac, 1e-8))
    s = 0.5 * (1 - math.cos(math.pi * t))
    if direction == "down":
        s = 1 - s
    return lo + (hi - lo) * s


@torch.no_grad()
def knn_monitor(encoder_fn, monitor, res, k=20, T=0.07):
    """k-NN on the *training* part of fold 0 of a labelled split: fixed 20 % queries vs 80 % references."""
    from sklearn.metrics import f1_score
    ds, split = monitor.split("/")
    arr, labels, fold, classes, info, _ = load_split(ds, split)
    tr, _ = train_test(labels, fold, 0, info["scheme"])
    g = np.random.RandomState(0)
    tr = tr[g.permutation(len(tr))][:12000]
    nq = len(tr) // 5
    q_idx, r_idx = np.sort(tr[:nq]), np.sort(tr[nq:])
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def feats(idx):
        out = []
        for i in range(0, len(idx), 256):
            x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[idx[i:i + 256]])).cuda(non_blocking=True))
            x = A.normalize(F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = encoder_fn(x.contiguous(memory_format=torch.channels_last))
            out.append(F.normalize(f.float(), dim=1))
        return torch.cat(out)

    fq, fr = feats(q_idx), feats(r_idx)
    yq = torch.as_tensor(labels[q_idx], device="cuda")
    yr = torch.as_tensor(labels[r_idx], device="cuda")
    w, nn_idx = (fq @ fr.T).topk(k, dim=1)
    votes = torch.zeros(len(fq), len(classes), device="cuda")
    votes.scatter_add_(1, yr[nn_idx], (w / T).exp())
    pred = votes.argmax(1)
    acc = (pred == yq).float().mean().item()
    f1 = f1_score(yq.cpu().numpy(), pred.cpu().numpy(), average="macro")
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return acc, f1


# ---------------------------------------------------------------------------------------------
def main():
    args = get_args()
    seed_all(args.seed)
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = os.path.join(RUNS, "ssl", args.name)
    log = Logger(out)
    save_json(vars(args), os.path.join(out, "args.json"))
    rng = np.random.default_rng(args.seed)

    pool = Pool(args.pool)
    usable = np.where(pool.keep)[0]
    spe = args.samples_per_epoch // args.bs
    total = spe * args.epochs
    log.log(msg=f"pool {args.pool}: {pool.n} frames ({len(usable)} usable, {pool.n_videos} videos), {spe} it/epoch")

    student = SiamNet(args.backbone, bool(args.pretrained), img_size=args.res).cuda()
    dim_feat = student.encoder.dim
    if args.method == "dino":
        student.dino = DinoHead(dim_feat, args.dino_k).cuda()
    student = student.to(memory_format=torch.channels_last)
    teacher = None
    if args.kd_teacher:  # frozen larger target network (compact model)
        teacher = SiamNet(args.kd_backbone, False, img_size=args.res)
        sd_t = torch.load(args.kd_teacher, map_location="cpu", weights_only=False)["teacher"]
        teacher.load_state_dict(sd_t)
        teacher = teacher.cuda().to(memory_format=torch.channels_last).eval()
        for p_ in teacher.parameters():
            p_.requires_grad = False
        log.log(msg=f"frozen target network {args.kd_backbone} from {args.kd_teacher}")
    elif args.ema:
        teacher = copy.deepcopy(student)
        for p_ in teacher.parameters():
            p_.requires_grad = False

    base_lr = args.lr * args.bs / 256
    groups = param_groups_wd(student.encoder, args.wd, lambda n: args.enc_lr_scale)
    heads = [student.projector] + ([student.dino] if args.method == "dino" else [])
    for h in heads:
        groups += param_groups_wd(h, args.wd)
    pred = param_groups_wd(student.predictor, args.wd)
    for g in pred:
        g["fixed_lr"] = args.method in ("simsiam", "intramix")
    opt = torch.optim.SGD(groups + pred, lr=base_lr, momentum=0.9)

    sched = A.AdaptiveRatio(args.alpha, args.rho_min, args.rho_max, args.rho_ramp, True, args.curriculum)
    inter = args.mix in ("mixup", "cutmix", "both", "manifold")
    p_cut = {"mixup": 0.0, "cutmix": 1.0, "both": args.p_cutmix}.get(args.mix, 0.0)
    need_book = inter or args.bal_anchor or (args.cross_frame and args.pair == "cluster")
    book = OnlineCodebook(args.n_clusters, 2048, "cuda") if need_book else None
    assign = np.full(pool.n, -1, np.int64)  # last cluster of every pool frame (for balanced anchors)
    center = torch.zeros(1, args.dino_k, device="cuda")

    start_ep = 0
    ck = os.path.join(out, "last.pth")
    if os.path.exists(ck):
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        student.load_state_dict(sd["student"])
        if teacher is not None and not args.kd_teacher:
            teacher.load_state_dict(sd["teacher"])
        opt.load_state_dict(sd["opt"])
        if book is not None and sd.get("book") is not None:
            book.C, book.hist = sd["book"][0].cuda(), sd["book"][1].cuda()
        assign = sd.get("assign", assign)
        center = sd.get("center", center.cpu()).cuda()
        start_ep = sd["epoch"] + 1
        rng = np.random.default_rng(args.seed + 1000 * start_ep)
        log.log(msg=f"resumed from epoch {start_ep}")

    step = start_ep * spe
    for ep in range(start_ep, args.epochs):
        prog_ep = ep / args.epochs
        # ----- sample the epoch: anchors (balanced or uniform), then their second-view frames
        w = np.ones(len(usable))
        if args.bal_anchor and book is not None and ep > 0:
            hist = book.hist.cpu().numpy()
            c = assign[usable]
            seen = c >= 0
            w[seen] = (hist[c[seen]] * pool.keep.sum() + 1.0) ** (-args.bal_gamma)
            w[~seen] = w[seen].mean() if seen.any() else 1.0
            w = np.minimum(w, args.bal_clip * w.mean())
        anchors = rng.choice(usable, size=spe * args.bs, replace=True, p=w / w.sum())
        gap = ramp(prog_ep, args.gap_min, args.gap_max, args.rho_ramp, args.gap_curriculum) if args.cross_frame else 0.0
        if not args.cross_frame:
            second = anchors.copy()
        elif args.pair == "window":
            second = pool.neighbour(anchors, gap, rng)
        elif args.pair == "video":
            second = pool.neighbour(anchors, 1e9, rng)
        elif args.pair == "any":
            second = rng.choice(usable, size=len(anchors))
        else:  # same pseudo-cluster (semantic partner), any video
            second = anchors.copy()
            if ep > 0:
                by_c = {}
                for i in usable[assign[usable] >= 0]:
                    by_c.setdefault(assign[i], []).append(i)
                by_c = {k: np.array(v) for k, v in by_c.items()}
                for j, i in enumerate(anchors):
                    cand = by_c.get(assign[i])
                    if cand is not None and len(cand) > 1:
                        second[j] = cand[rng.integers(len(cand))]
        second = np.where(pool.keep[second], second, anchors)
        A_ = anchors.reshape(spe, args.bs)
        S_ = second.reshape(spe, args.bs)
        if args.loader == "threads":
            loader = Prefetcher(pool, A_, S_, threads=args.workers)
        else:
            loader = DataLoader(EpochBatches(pool, A_, S_), batch_size=None, shuffle=False, num_workers=args.workers,
                                pin_memory=True, prefetch_factor=4)

        set_train(student, args.freeze_bn)
        if teacher is not None and not args.kd_teacher:
            set_train(teacher, args.freeze_bn)
        t0 = time.time()
        agg = {}
        for it, (xa_u8, xs_u8, ia, is_) in enumerate(loader):
            prog = step / total
            lr = cosine(base_lr, 0.0, step, total, int(args.warmup * spe))
            for g in opt.param_groups:
                g["lr"] = (base_lr if g.get("fixed_lr") else lr) * g["lr_scale"]
            xa = A.to_float(xa_u8.cuda(non_blocking=True))
            xs = xa if torch.equal(ia, is_) else A.to_float(xs_u8.cuda(non_blocking=True))
            b = xa.shape[0]
            v1 = A.ssl_view(xa, args.res)
            v2 = A.ssl_view(xs, args.res)
            stats = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.method in ("abmix", "byol") and (inter or args.cross_frame or args.method == "abmix"):
                    # ---------------- ABMix family (BYOL target network) ----------------
                    with torch.no_grad():
                        net_t = teacher if teacher is not None else student
                        to = net_t(torch.cat([v1, v2]))
                        tz = to["z"].float()
                        z1t, z2t = tz[:b], tz[b:]
                        is_pair = (ia != is_).cuda(non_blocking=True)
                        if args.cross_frame and args.gate_q > 0 and is_pair.any():
                            g = to["feat"].float()
                            g = F.normalize(g - g.mean(0, keepdim=True), dim=1)
                            sim = g[:b] @ g[b:].T                       # anchor i vs second view j
                            own = sim.diagonal()
                            rank = (sim > own[:, None]).float().mean(1)  # share of the batch closer than its own neighbour
                            bad = is_pair & (rank > args.gate_q)
                            stats["gate"] = (bad.float().sum() / is_pair.float().sum()).item()
                            stats["pair_cos"] = own[is_pair].mean().item()
                            if bad.any():  # fall back to a second view of the anchor frame
                                v2 = v2.clone()
                                v2[bad] = A.ssl_view(xa[bad], args.res)
                                # recompute the whole batch so that every target sees the same BN statistics
                                z2t = net_t(v2)["z"].float()
                        a_ = book.assign(z1t) if book is not None else None
                    if inter:
                        with torch.no_grad():
                            wts = book.hist[a_].clamp_min(1e-8).pow(-args.bal_gamma) if args.balanced \
                                else torch.ones(b, device="cuda")
                            partner = A.balanced_partners(wts)
                            if args.ratio == "curriculum":
                                ratio = sched.sample(b, prog, "cuda")
                            elif args.ratio == "fixed":
                                ratio = torch.full((b,), args.fixed_r, device="cuda")
                            elif args.ratio == "beta":
                                ratio = torch.distributions.Beta(args.alpha, args.alpha).sample((b,)).cuda()
                            else:  # similarity-scaled: similar partners are mixed more strongly
                                s = F.cosine_similarity(z1t, z1t[partner], dim=1).clamp(0, 1)
                                ratio = sched.cap(prog) * s
                        if args.mix == "manifold":  # mix pooled features instead of pixels
                            lam = 1 - ratio
                            so = student(torch.cat([v1, v2]))
                            g2 = so["feat"][b:]
                            gm = lam[:, None] * g2 + (1 - lam[:, None]) * g2[partner]
                            pm = student.predictor(student.projector(gm))
                            p1 = so["p"][:b]
                        else:
                            with torch.no_grad():
                                M, lam, _ = A.mixing_maps(b, args.res, args.res, ratio, p_cut, "cuda")
                                m2 = A.apply_mix(v2, partner, M).contiguous(memory_format=torch.channels_last)
                            so = student(torch.cat([v1, m2]))
                            p1, pm = so["p"][:b], so["p"][b:]
                        l_inv = ncos(p1, z2t).mean()
                        l_mix = (lam * ncos(pm, z1t) + (1 - lam) * ncos(pm, z1t[partner])).mean()
                        loss = 0.5 * (l_inv + l_mix)
                        stats.update(l_inv=l_inv.item(), l_mix=l_mix.item(), ratio=ratio.mean().item())
                    else:
                        so = student(torch.cat([v1, v2]))
                        p1, p2 = so["p"][:b], so["p"][b:]
                        loss = 0.5 * (ncos(p1, z2t).mean() + ncos(p2, z1t).mean())
                    zs = z1t
                elif args.method in ("simsiam", "intramix", "byol"):
                    if args.mix == "intra":  # SimSiam + intra-image Mixup of the two views
                        a_t = 1.0 - prog * (1.0 - 0.2)
                        cap = 0.5 - prog * (0.5 - 0.1)
                        lam_v = torch.distributions.Beta(a_t, a_t).sample((b,)).cuda().clamp(max=cap).view(b, 1, 1, 1)
                        v2 = (lam_v * v1 + (1 - lam_v) * v2).contiguous(memory_format=torch.channels_last)
                    so = student(torch.cat([v1, v2]))
                    p1, p2 = so["p"][:b], so["p"][b:]
                    if teacher is not None:
                        with torch.no_grad():
                            tz = teacher(torch.cat([v1, v2]))["z"].float()
                        z1, z2 = tz[:b], tz[b:]
                    else:
                        z1, z2 = so["z"][:b].detach(), so["z"][b:].detach()
                    loss = 0.5 * (ncos(p1, z2).mean() + ncos(p2, z1).mean())
                    zs, a_ = z1, None
                elif args.method == "simclr":
                    so = student(torch.cat([v1, v2]))
                    loss = nt_xent(so["z"][:b], so["z"][b:], args.temp)
                    zs, a_ = so["z"][:b].detach().float(), None
                elif args.method == "mocov3":
                    so = student(torch.cat([v1, v2]))
                    with torch.no_grad():
                        tz = teacher(torch.cat([v1, v2]))["z"].float()
                    p1, p2 = so["p"][:b], so["p"][b:]
                    loss = 2 * args.temp * 0.5 * (info_nce(p1, tz[b:], args.temp) + info_nce(p2, tz[:b], args.temp))
                    zs, a_ = tz[:b], None
                else:  # dino
                    sf = student.encoder(torch.cat([v1, v2]))
                    s_out = student.dino(sf[-1].float().mean(dim=(2, 3)))
                    with torch.no_grad():
                        tf = teacher.encoder(torch.cat([v1, v2]))
                        t_out = teacher.dino(tf[-1].float().mean(dim=(2, 3))).float()
                        t_temp = 0.04 + (0.07 - 0.04) * min(1.0, prog / 0.3)
                        t_p = F.softmax((t_out - center) / t_temp, dim=1)
                    s_lp = F.log_softmax(s_out.float() / 0.1, dim=1)
                    loss = 0.5 * (torch.sum(-t_p[b:] * s_lp[:b], 1).mean() + torch.sum(-t_p[:b] * s_lp[b:], 1).mean())
                    with torch.no_grad():
                        center = 0.9 * center + 0.1 * t_out.mean(0, keepdim=True)
                        zs = teacher.projector(tf[-1].float().mean(dim=(2, 3))[:b]).float()
                    a_ = None

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step < args.head_warm * spe:  # random heads must not push gradients into the pre-trained encoder
                for p_ in student.encoder.parameters():
                    p_.grad = None
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip)
            opt.step()
            if teacher is not None and not args.kd_teacher:
                m = 1 - (1 - args.ema_m) * (math.cos(math.pi * prog) + 1) / 2
                ema_update(teacher, student, m)
            with torch.no_grad():
                if book is not None:
                    if a_ is None:
                        a_ = book.assign(zs)
                    book.update(zs, a_, step)
                    assign[ia.numpy()] = a_.cpu().numpy()
                    stats["clu_ent"] = book.entropy()
                stats["z_std"] = F.normalize(zs.float(), dim=1).std(0).mean().item() * math.sqrt(zs.shape[1])
            stats.update(loss=loss.item(), gn=float(gn))
            for k_, v_ in stats.items():
                agg[k_] = agg.get(k_, 0.0) + v_
            step += 1
            if it % 100 == 0:
                print(f"ep {ep} it {it}/{spe} loss {loss.item():.4f} lr {lr:.2e} "
                      f"{(time.time() - t0) / (it + 1):.3f}s/it", flush=True)

        rec = {k_: v_ / spe for k_, v_ in agg.items()}
        rec.update(epoch=ep, lr=lr, gap=gap, cap=sched.cap(prog), epoch_min=round((time.time() - t0) / 60, 2),
                   frac_video_pairs=float(np.mean(anchors != second)))
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1 or ep == 0:
            net = teacher if teacher is not None and not args.kd_teacher else student
            net.eval()
            for mon in args.monitor.split(","):
                acc, f1 = knn_monitor(lambda z: net.encoder(z)[-1].float().mean(dim=(2, 3)), mon, args.res)
                tag = mon.split("/")[0]
                rec.update({f"knn_acc_{tag}": acc, f"knn_f1_{tag}": f1})
        log.log(**rec)
        sd = {"student": student.state_dict(),
              "teacher": teacher.state_dict() if teacher is not None and not args.kd_teacher else None,
              "opt": opt.state_dict(), "epoch": ep, "args": vars(args),
              "book": (book.C.cpu(), book.hist.cpu()) if book is not None else None,
              "assign": assign, "center": center.cpu()}
        torch.save(sd, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        if (ep + 1) % args.save_every == 0 or ep == args.epochs - 1:
            net_sd = (teacher if teacher is not None and not args.kd_teacher else student).state_dict()
            torch.save({"teacher": net_sd, "epoch": ep, "args": vars(args)}, os.path.join(out, f"ep{ep + 1:03d}.pth"))
        rng = np.random.default_rng(args.seed + 1000 * (ep + 1))
    os.replace(os.path.join(out, f"ep{args.epochs:03d}.pth"), os.path.join(out, "final.pth"))
    os.remove(ck)


if __name__ == "__main__":
    main()
