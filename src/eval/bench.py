"""Model size and speed of every classifier: parameters, GFLOPs (fvcore, one 224x224 image),
throughput (batch 128) and batch-1 latency, bf16 autocast, one A100."""
import json
import os
import sys
import time

import torch
from fvcore.nn import FlopCountAnalysis

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.models import BASELINES, Classifier, TimmClassifier, build_encoder  # noqa: E402
from common.utils import RUNS  # noqa: E402


def flops(m, s=224):
    m = m.cpu().eval()
    f = FlopCountAnalysis(m, torch.randn(1, 3, s, s))
    f.unsupported_ops_warnings(False)
    f.uncalled_modules_warnings(False)
    return f.total() / 1e9


@torch.no_grad()
def speed(m, s=224, bs=128, iters=50):
    m = m.cuda().eval().to(memory_format=torch.channels_last)
    out = {}
    for b, key in [(bs, "throughput_img_s"), (1, "latency_ms")]:
        x = torch.randn(b, 3, s, s, device="cuda").to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(15):
                m(x)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(iters):
                m(x)
            torch.cuda.synchronize()
        dt = (time.time() - t) / iters
        out[key] = b / dt if b > 1 else dt * 1000
    return out


def main():
    torch.backends.cudnn.benchmark = True
    res = {"device": torch.cuda.get_device_name(0), "models": {}}
    models = {k: (lambda k=k: TimmClassifier(k, 16, pretrained=False)) for k in BASELINES}
    # encoders pre-trained with ABMix in this study (same GAP + linear head as in fine-tuning)
    for b in ("dte", "dte_n", "resnet50", "vits16"):
        models["enc_" + b] = lambda b=b: Classifier(build_encoder(b, False), 16)
    for name, fn in models.items():
        m = fn()
        r = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, "gflops": flops(m)}
        r.update(speed(m))
        res["models"][name] = r
        print(name, {k: round(v, 2) for k, v in r.items()}, flush=True)
        del m
        torch.cuda.empty_cache()
    os.makedirs(os.path.join(RUNS, "bench"), exist_ok=True)
    json.dump(res, open(os.path.join(RUNS, "bench", "bench_a100.json"), "w"), indent=1)
    ssl_cost(res)


def ssl_cost(res):
    """Pre-training cost per method from the training logs: minutes per epoch (median over epochs; every epoch
    has the same number of samples) and GPU-hours of the full schedule. Peak memory is not logged."""
    import statistics
    out = {}
    for name in sorted(os.listdir(os.path.join(RUNS, "ssl"))):
        f = os.path.join(RUNS, "ssl", name, "log.jsonl")
        if name.startswith(("smoke", "pl_")) or not os.path.exists(f):
            continue
        recs = [json.loads(l) for l in open(f) if '"epoch_min"' in l]
        if not recs:
            continue
        m = statistics.median(r["epoch_min"] for r in recs)
        out[name] = {"epochs_logged": len(recs), "min_per_epoch": m}
    res["ssl_cost"] = out
    json.dump(res, open(os.path.join(RUNS, "bench", "bench_a100.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
