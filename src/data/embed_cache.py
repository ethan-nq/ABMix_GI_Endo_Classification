"""ImageNet embeddings (DTE / CoAtNet-0, global average pool, L2-normalised, fp16) of every image of a cache.
Used only for near-duplicate detection between datasets / folds.

usage: embed_cache.py stem [stem ...]   ->  data/cache/<stem>_emb.npy  (N, 768) float16
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import gpu_aug as A  # noqa: E402
from common.models import build_encoder  # noqa: E402
from common.registry import open_u8  # noqa: E402
from common.utils import CACHE  # noqa: E402


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    enc = build_encoder("dte", pretrained=True, img_size=224).cuda().eval()
    for stem in sys.argv[1:]:
        out = os.path.join(CACHE, f"{stem}_emb.npy")
        if os.path.exists(out):
            print("exists", out)
            continue
        arr = open_u8(stem)
        feats = np.zeros((len(arr), enc.dim), np.float16)
        for i in range(0, len(arr), 512):
            x = A.to_float(torch.from_numpy(np.ascontiguousarray(arr[i:i + 512])).cuda())
            x = A.normalize(F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = enc(x.contiguous(memory_format=torch.channels_last))[-1].float().mean(dim=(2, 3))
            feats[i:i + len(x)] = F.normalize(f, dim=1).cpu().numpy().astype(np.float16)
            if i % 51200 == 0:
                print(stem, i, len(arr), flush=True)
        np.save(out + ".tmp.npy", feats)
        os.replace(out + ".tmp.npy", out)
        print("done", stem, feats.shape, flush=True)


if __name__ == "__main__":
    main()
