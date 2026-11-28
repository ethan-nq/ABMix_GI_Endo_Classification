"""Siamese self-supervised pre-training on HyperKvasir-unlabelled (99,417 frames).

Methods (all share the encoder, data, augmentation and optimiser budget)
  simsiam       SimSiam (stop-gradient, no target network)
  intra_mixup   SimSiam + intra-image mixup of the two views of one image (C-Mixup style;
                Beta coefficient whose shape and cap decay linearly)
  byol          BYOL (EMA target network)
  abmix         ABMix (ours): EMA target network; the second view is mixed with a view of a
                *different* image (Mixup or CutMix); the prediction of the mixed view must match the
                lam-weighted targets of both source images; partners are drawn cluster-balanced
                from an online codebook; the partner share follows an easy-to-hard curriculum.
Each component is a flag (--ema, --mix, --curriculum, --balanced) so every ablation is one run.
With --mix none, abmix is exactly BYOL; with --ema 0 --mix intra it is the intra-image baseline.
"""
import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import gpu_aug as A  # noqa: E402
from common.data import BatchMemmap, cls_arrays, load_split, make_loader, ssl_arrays  # noqa: E402
from common.models import SiamNet  # noqa: E402
from common.utils import (RUNS, Logger, all_reduce_mean, cosine, ema_update, is_main, param_groups_wd,  # noqa: E402
                          save_json, seed_all, setup_ddp)

PRESETS = {
    "simsiam": dict(ema=0, mix="none"),
    "intra_mixup": dict(ema=0, mix="intra"),
    "byol": dict(ema=1, mix="none"),
    "abmix": dict(ema=1, mix="both"),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--method", default="abmix", choices=list(PRESETS))
    p.add_argument("--backbone", default="dte", choices=["dte", "single_scale"])
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--subset", type=float, default=0.5, help="fraction of the unlabelled set per epoch")
    p.add_argument("--bs", type=int, default=128, help="per-GPU batch")
    p.add_argument("--res", type=int, default=224)
    p.add_argument("--lr", type=float, default=0.05, help="SGD lr for a global batch of 256")
    p.add_argument("--enc_lr_scale", type=float, default=-1, help="-1: 0.4 if pretrained else 1.0")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=2)
    p.add_argument("--clip", type=float, default=3.0)
    p.add_argument("--ema_m", type=float, default=0.99, help="base EMA momentum (cosine to 1)")
    p.add_argument("--head_warm", type=float, default=0, help="epochs with a frozen encoder (heads warm up first)")
    p.add_argument("--freeze_bn", type=int, default=-1,
                   help="keep the encoder's BatchNorm statistics of the initialisation (-1: yes iff pretrained)")
    # components (None -> preset of --method)
    p.add_argument("--ema", type=int, default=None)
    p.add_argument("--mix", default=None, choices=["none", "intra", "mixup", "cutmix", "both"])
    p.add_argument("--curriculum", default="up", choices=["up", "down", "fixed"])
    p.add_argument("--balanced", type=int, default=1)
    p.add_argument("--bal_gamma", type=float, default=0.5)
    p.add_argument("--n_clusters", type=int, default=128)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--rho_min", type=float, default=0.1)
    p.add_argument("--rho_max", type=float, default=0.5)
    p.add_argument("--rho_ramp", type=float, default=0.5)
    p.add_argument("--p_cutmix", type=float, default=0.5)
    # misc
    p.add_argument("--eval_every", type=int, default=2)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    for k, v in PRESETS[a.method].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.freeze_bn < 0:
        a.freeze_bn = int(bool(a.pretrained))
    if a.enc_lr_scale < 0:
        a.enc_lr_scale = 0.4 if a.pretrained else 1.0
    return a


def set_train(net, freeze_bn):
    """train mode, but the encoder's BatchNorm layers keep the running statistics of the initialisation:
    statistics of strongly augmented / mixed views would otherwise replace the ImageNet ones."""
    net.train()
    if freeze_bn:
        for m in net.encoder.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()


def ncos(p, z):
    """1 - cos(p, z) per sample (z is a target: no gradient)."""
    return 1 - F.cosine_similarity(p.float(), z.float().detach(), dim=-1)


class OnlineCodebook:
    """Spherical online k-means over target embeddings; tracks cluster frequencies for balancing."""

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
        if dist.is_initialized():
            dist.all_reduce(sums)
            dist.all_reduce(cnt)
        hit = cnt > 0
        self.C[hit] = F.normalize(self.m * self.C[hit] + (1 - self.m) * sums[hit] / cnt[hit, None], dim=1)
        self.hist.mul_(self.m).add_(cnt / cnt.sum(), alpha=1 - self.m)
        if step % 200 == 0:  # re-seed dead clusters from the current batch
            dead = torch.where(self.hist < 1.0 / (20 * self.k))[0]
            if len(dead):
                src = z[torch.randint(0, z.shape[0], (len(dead),), device=z.device)]
                if dist.is_initialized():
                    dist.broadcast(src, 0)
                self.C[dead] = src
                self.hist[dead] = 1.0 / self.k

    def entropy(self):
        h = self.hist / self.hist.sum()
        return float(-(h * h.clamp_min(1e-12).log()).sum() / math.log(self.k))


@torch.no_grad()
def knn_eval(encoder_fn, res, k=20, T=0.07):
    """k-NN monitor, 16-class protocol: fold 0 of the 5-fold split queries folds 1-4."""
    from sklearn.metrics import f1_score
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    # TF32 changes the features of drifted (SimSiam-type) encoders by several k-NN points: evaluate without it
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    labels, classes, fold, keep = load_split(16, "five")
    arr = cls_arrays(256)[0]
    idx = np.where(keep)[0]
    feats = []
    for i in range(0, len(idx), 256):
        x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[idx[i:i + 256]])).cuda(non_blocking=True))
        x = A.normalize(F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = encoder_fn(x)
        feats.append(F.normalize(f.float(), dim=1))
    feats = torch.cat(feats)
    y = torch.as_tensor(labels[idx], device="cuda")
    te = torch.as_tensor(fold[idx] == 0, device="cuda")
    tr = ~te
    sim = feats[te] @ feats[tr].T
    w, nn_idx = sim.topk(k, dim=1)
    votes = torch.zeros(int(te.sum()), len(classes), device="cuda")
    votes.scatter_add_(1, y[tr][nn_idx], (w / T).exp())
    pred = votes.argmax(1)
    acc = (pred == y[te]).float().mean().item()
    f1 = f1_score(y[te].cpu().numpy(), pred.cpu().numpy(), average="macro")
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return acc, f1


def main():
    args = get_args()
    rank, world, local = setup_ddp()
    seed_all(args.seed + rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = os.path.join(RUNS, "ssl", args.name)
    log = Logger(out)
    if is_main():
        save_json(vars(args), os.path.join(out, "args.json"))

    ds = BatchMemmap(ssl_arrays(256))
    if args.subset < 1:
        g = np.random.RandomState(0)
        ds.index = np.sort(g.choice(len(ds), int(len(ds) * args.subset), replace=False))
    loader = make_loader(ds, args.bs, train=True, workers=args.workers, seed=args.seed)
    spe = len(loader)
    total = spe * args.epochs

    student = SiamNet(args.backbone, bool(args.pretrained), img_size=args.res).cuda()
    student = student.to(memory_format=torch.channels_last)
    if world > 1:
        student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)
    teacher = None
    if args.ema:
        teacher = copy.deepcopy(student)
        for p_ in teacher.parameters():
            p_.requires_grad = False
    s_ddp = DDP(student, device_ids=[local], broadcast_buffers=False) if world > 1 else student

    gbs = args.bs * world
    base_lr = args.lr * gbs / 256
    groups = param_groups_wd(student.encoder, args.wd, lambda n: args.enc_lr_scale)
    groups += param_groups_wd(student.projector, args.wd)
    pred = param_groups_wd(student.predictor, args.wd)
    for g in pred:
        g["fixed_lr"] = not args.ema  # SimSiam: constant predictor lr
    opt = torch.optim.SGD(groups + pred, lr=base_lr, momentum=0.9)

    sched = A.AdaptiveRatio(args.alpha, args.rho_min, args.rho_max, args.rho_ramp, True, args.curriculum)
    inter = args.mix in ("mixup", "cutmix", "both")
    p_cut = {"mixup": 0.0, "cutmix": 1.0, "both": args.p_cutmix}.get(args.mix, 0.0)
    book = OnlineCodebook(args.n_clusters, 2048, "cuda") if inter else None

    start_ep = 0
    ck = os.path.join(out, "last.pth")
    if os.path.exists(ck):
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        student.load_state_dict(sd["student"])
        if teacher is not None:
            teacher.load_state_dict(sd["teacher"])
        opt.load_state_dict(sd["opt"])
        if book is not None and sd.get("book") is not None:
            book.C, book.hist = sd["book"][0].cuda(), sd["book"][1].cuda()
        start_ep = sd["epoch"] + 1
        log.log(msg=f"resumed from epoch {start_ep}")

    step = start_ep * spe
    for ep in range(start_ep, args.epochs):
        if hasattr(loader.sampler, "sampler") and hasattr(loader.sampler.sampler, "set_epoch"):
            loader.sampler.sampler.set_epoch(ep)
        set_train(student, args.freeze_bn)
        if teacher is not None:
            set_train(teacher, args.freeze_bn)
        t0 = time.time()
        agg = {}
        for it, (batch, _) in enumerate(loader):
            prog = step / total
            lr = cosine(base_lr, 0.0, step, total, int(args.warmup * spe))
            for g in opt.param_groups:
                g["lr"] = (base_lr if g.get("fixed_lr") else lr) * g["lr_scale"]
            x = A.to_float(batch[0].cuda(non_blocking=True))
            b = x.shape[0]
            v1 = A.ssl_view(x, args.res)
            v2 = A.ssl_view(x, args.res)
            stats = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if inter:
                    with torch.no_grad():
                        if teacher is not None:
                            tz = teacher(torch.cat([v1, v2]))["z"].float()
                            z1t, z2t = tz[:b], tz[b:]
                        a_ = None
                    if teacher is None:  # no target network: targets come from the student itself (stop-grad)
                        with torch.no_grad():
                            zt = student(torch.cat([v1, v2]))["z"].float()
                        z1t, z2t = zt[:b], zt[b:]
                    with torch.no_grad():
                        a_ = book.assign(z1t)
                        w = book.hist[a_].clamp_min(1e-8).pow(-args.bal_gamma) if args.balanced \
                            else torch.ones(b, device="cuda")
                        partner = A.balanced_partners(w)
                        ratio = sched.sample(b, prog, "cuda")
                        M, lam, is_cut = A.mixing_maps(b, args.res, args.res, ratio, p_cut, "cuda")
                        m2 = A.apply_mix(v2, partner, M).contiguous(memory_format=torch.channels_last)
                    so = s_ddp(torch.cat([v1, m2]))
                    p1, pm = so["p"][:b], so["p"][b:]
                    l_inv = ncos(p1, z2t).mean()
                    l_mix = (lam * ncos(pm, z1t) + (1 - lam) * ncos(pm, z1t[partner])).mean()
                    loss = 0.5 * (l_inv + l_mix)
                    stats.update(l_inv=l_inv.item(), l_mix=l_mix.item(), ratio=ratio.mean().item(),
                                 cap=sched.cap(prog))
                    zs = z1t
                else:
                    if args.mix == "intra":  # intra-image baseline: mix the two views of the same image
                        a_t = 1.0 - prog * (1.0 - 0.2)
                        cap = 0.5 - prog * (0.5 - 0.1)
                        lam_v = torch.distributions.Beta(a_t, a_t).sample((b,)).cuda().clamp(max=cap).view(b, 1, 1, 1)
                        v2 = (lam_v * v1 + (1 - lam_v) * v2).contiguous(memory_format=torch.channels_last)
                        stats["lam"] = lam_v.mean().item()
                    so = s_ddp(torch.cat([v1, v2]))
                    p1, p2 = so["p"][:b], so["p"][b:]
                    if teacher is not None:
                        with torch.no_grad():
                            tz = teacher(torch.cat([v1, v2]))["z"].float()
                        z1, z2 = tz[:b], tz[b:]
                    else:
                        z1, z2 = so["z"][:b].detach(), so["z"][b:].detach()
                    loss = 0.5 * (ncos(p1, z2).mean() + ncos(p2, z1).mean())
                    zs = z1

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step < args.head_warm * spe:  # random heads must not push gradients into the pre-trained encoder
                for p_ in student.encoder.parameters():
                    p_.grad = None
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip)
            opt.step()
            if teacher is not None:
                m = 1 - (1 - args.ema_m) * (math.cos(math.pi * prog) + 1) / 2
                ema_update(teacher, student, m)
            with torch.no_grad():
                if book is not None:
                    book.update(z1t, a_, step)
                    stats["clu_ent"] = book.entropy()
                stats["z_std"] = F.normalize(zs.float(), dim=1).std(0).mean().item() * math.sqrt(zs.shape[1])
            stats.update(loss=loss.item(), gn=float(gn))
            for k_, v_ in stats.items():
                agg[k_] = agg.get(k_, 0.0) + v_
            step += 1
            if is_main() and it % 100 == 0:
                print(f"ep {ep} it {it}/{spe} loss {loss.item():.4f} lr {lr:.2e} "
                      f"{(time.time() - t0) / (it + 1):.3f}s/it", flush=True)

        rec = {k_: v_ / spe for k_, v_ in agg.items()}
        rec.update(epoch=ep, lr=lr, epoch_min=round((time.time() - t0) / 60, 2))
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1 or ep == 0:
            if is_main():
                net = teacher if teacher is not None else student
                net.eval()
                acc, f1 = knn_eval(lambda z: net.encoder(z)[-1].float().mean(dim=(2, 3)), args.res)
                rec.update(knn_acc=acc, knn_f1=f1)
            if world > 1:
                dist.barrier()
        log.log(**rec)
        if is_main():
            sd = {"student": student.state_dict(), "teacher": teacher.state_dict() if teacher is not None else None,
                  "opt": opt.state_dict(), "epoch": ep, "args": vars(args),
                  "book": (book.C.cpu(), book.hist.cpu()) if book is not None else None}
            torch.save(sd, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if (ep + 1) % args.save_every == 0 or ep == args.epochs - 1:
                net_sd = (teacher if teacher is not None else student).state_dict()
                torch.save({"teacher": net_sd, "epoch": ep, "args": vars(args)},
                           os.path.join(out, f"ep{ep + 1:03d}.pth"))
        if world > 1:
            dist.barrier()
    if is_main():
        os.replace(os.path.join(out, f"ep{args.epochs:03d}.pth"), os.path.join(out, "final.pth"))
        os.remove(ck)  # optimiser state is not needed once training is complete
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
