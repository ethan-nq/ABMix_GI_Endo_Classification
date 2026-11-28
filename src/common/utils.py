import csv
import datetime
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.path.join(ROOT, "data", "cache")
RUNS = os.path.join(ROOT, "runs")


def setup_ddp():
    if "RANK" in os.environ:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, local


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def all_reduce_mean(t):
    if dist.is_initialized():
        t = t.clone()
        dist.all_reduce(t)
        t /= dist.get_world_size()
    return t


def all_gather_cat(t):
    if not dist.is_initialized():
        return t
    out = [torch.zeros_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t.contiguous())
    return torch.cat(out)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def cosine(base, final, step, total, warmup=0, start=0.0):
    if step < warmup:
        return start + (base - start) * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * min(1.0, p)))


class Logger:
    def __init__(self, out_dir, name="log"):
        self.out_dir = out_dir
        self.t0 = time.time()
        if is_main():
            os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"{name}.jsonl")

    def log(self, **kw):
        if not is_main():
            return
        kw["time_min"] = round((time.time() - self.t0) / 60, 2)
        with open(self.path, "a") as f:
            f.write(json.dumps(kw) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def ema_update(teacher, student, m):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(m).add_(ps.detach(), alpha=1 - m)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


def param_groups_wd(model, wd, lr_scale_fn=None):
    """No weight decay on norms/biases/positional tables; optional layer-wise lr scaling."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or n.endswith(".bias") or "relative_position" in n or "pos_embed" in n
        scale = lr_scale_fn(n) if lr_scale_fn else 1.0
        key = (no_wd, scale)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_wd else wd, "lr_scale": scale}
        groups[key]["params"].append(p)
    return list(groups.values())
