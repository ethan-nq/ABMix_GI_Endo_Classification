"""Encoders, Siamese SSL heads and classifiers.

DeepTokenEncoder (backbone 'dte'): hierarchical MBConv-Transformer encoder in the CoAtNet-0 layout
(MBConv stages at strides 4/8, relative-position Transformer stages at strides 16/32), initialised
with ImageNet-1k weights; relative position bias keeps it resolution-agnostic. 'dte_n' is the compact
encoder of ABMix-S (CoAtNet-nano layout).

Single-scale encoder (backbone 'single_scale'): MBConv stem (stride 8) + 1x1 embedding, a strided 3x3
tokenizer, learned absolute positions and pre-norm Transformer blocks on one token grid. Used only as a
from-scratch reference.
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_
from timm.models.vision_transformer import Block

# hierarchical encoders that expose a feature pyramid (used as SSL backbones)
PYRAMID = {
    "dte": ("coatnet_0_rw_224.sw_in1k", (1, 2, 3, 4)),
    "coatnet0": ("coatnet_0_rw_224.sw_in1k", (1, 2, 3, 4)),
    "resnet50": ("resnet50.a1_in1k", (1, 2, 3, 4)),
    "dte_n": ("coatnet_nano_rw_224.sw_in1k", (1, 2, 3, 4)),      # compact DTE (CoAtNet-nano layout)
    "resnet18": ("resnet18.a1_in1k", (1, 2, 3, 4)),
    "vits16": ("vit_small_patch16_224.augreg_in1k", (8, 9, 10, 11)),
}

# supervised classification baselines (ImageNet-1k weights, timm ids; 'tv:' = torchvision)
BASELINES = {
    "alexnet": "tv:alexnet",
    "resnet18": "resnet18.a1_in1k",
    "resnet50": "resnet50.a1_in1k",
    "mobilenetv2": "mobilenetv2_100.ra_in1k",
    "vgg19": "vgg19_bn.tv_in1k",
    "densenet121": "densenet121.ra_in1k",
    "convnextv2t": "convnextv2_tiny.fcmae_ft_in1k",
    "effv2s": "tf_efficientnetv2_s.in1k",
    "maxvitt": "maxvit_tiny_tf_224.in1k",
    "fastvit": "fastvit_sa12.apple_in1k",
    "deit3s": "deit3_small_patch16_224.fb_in1k",
    "swint": "swin_tiny_patch4_window7_224.ms_in1k",
}


# ------------------------------------------------------------------------------------------
# Single-scale encoder (from-scratch reference)
# ------------------------------------------------------------------------------------------
class MBConv(nn.Module):
    def __init__(self, cin, cout, stride=1, expand=4):
        super().__init__()
        mid = cin * expand
        self.block = nn.Sequential(
            nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.GELU(),
            nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False), nn.BatchNorm2d(mid), nn.GELU(),
            nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                                       nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        s = x if self.short is None else self.short(x)
        return s + self.block(x)


class SingleScaleEncoder(nn.Module):
    def __init__(self, img_size=224, embed=384, depth=8, heads=6, stem=(32, 64, 128), drop_path=0.0):
        super().__init__()
        c1, c2, c3 = stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, 2, 1, bias=False), nn.BatchNorm2d(c1), nn.GELU(),   # /2
            MBConv(c1, c2, 2), MBConv(c2, c2),                                        # /4
            MBConv(c2, c3, 2), MBConv(c3, c3))                                        # /8
        self.embed = nn.Conv2d(c3, embed, 1)
        self.tokenizer = nn.Conv2d(embed, embed, 3, 2, 1)                             # /16
        self.grid = img_size // 16
        self.pos = nn.Parameter(torch.zeros(1, self.grid * self.grid, embed))
        trunc_normal_(self.pos, std=0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.Sequential(*[Block(embed, heads, 4.0, qkv_bias=True, drop_path=dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(embed)
        self.channels = [embed]
        self.name = "single_scale"
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        z = self.tokenizer(self.embed(self.stem(x)))
        b, c, h, w = z.shape
        t = z.flatten(2).transpose(1, 2)
        pos = self.pos
        if h != self.grid or w != self.grid:
            pos = F.interpolate(pos.reshape(1, self.grid, self.grid, c).permute(0, 3, 1, 2), size=(h, w),
                                mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, h * w, c)
        t = self.norm(self.blocks(t + pos))
        return [t.transpose(1, 2).reshape(b, c, h, w)]

    @property
    def dim(self):
        return self.channels[-1]


class PyramidEncoder(nn.Module):
    """timm backbone returning [C2, C3, C4, C5] (NCHW). dte = CoAtNet-0 layout."""

    def __init__(self, name="dte", pretrained=True, img_size=224, drop_path=0.0):
        super().__init__()
        tid, idx = PYRAMID[name]
        kw = dict(pretrained=pretrained, features_only=True, out_indices=idx)
        if drop_path > 0:
            kw["drop_path_rate"] = drop_path
        if "coatnet" in tid or "vit_" in tid:
            kw["img_size"] = img_size
        self.body = timm.create_model(tid, **kw)
        self.channels = self.body.feature_info.channels()
        self.name = name

    def forward(self, x):
        return self.body(x)

    @property
    def dim(self):
        return self.channels[-1]


def build_encoder(name="dte", pretrained=True, img_size=224, drop_path=0.0):
    if name == "single_scale":
        return SingleScaleEncoder(img_size=img_size, drop_path=drop_path)
    return PyramidEncoder(name, pretrained, img_size, drop_path)


def global_pool(feats):
    return feats[-1].float().mean(dim=(2, 3))


# ------------------------------------------------------------------------------------------
# Siamese SSL network (SimSiam / BYOL / ABMix)
# ------------------------------------------------------------------------------------------
class SiamNet(nn.Module):
    def __init__(self, backbone="dte", pretrained=True, proj_dim=2048, pred_dim=512, img_size=224):
        super().__init__()
        self.encoder = build_encoder(backbone, pretrained, img_size)
        d = self.encoder.dim
        self.projector = nn.Sequential(
            nn.Linear(d, proj_dim, bias=False), nn.BatchNorm1d(proj_dim), nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False), nn.BatchNorm1d(proj_dim), nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False), nn.BatchNorm1d(proj_dim, affine=False))
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, pred_dim, bias=False), nn.BatchNorm1d(pred_dim), nn.ReLU(inplace=True),
            nn.Linear(pred_dim, proj_dim))

    def forward(self, x):
        g = global_pool(self.encoder(x))
        z = self.projector(g)
        return {"feat": g, "z": z, "p": self.predictor(z)}


# ------------------------------------------------------------------------------------------
# Classifiers
# ------------------------------------------------------------------------------------------
class TokenAttnPool(nn.Module):
    """Gated attention pooling over the final token grid, concatenated with average pooling.

    a_n = softmax_n( w^T tanh(V t_n) * sigmoid(U t_n) );  f = [mean_n t_n ; sum_n a_n t_n]
    Lets the head focus on small, localised findings (e.g. a short Barrett segment) that average
    pooling dilutes.
    """

    def __init__(self, dim, hidden=256):
        super().__init__()
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, fmap):
        t = fmap.float().flatten(2).transpose(1, 2)  # B, N, C
        a = self.w(torch.tanh(self.V(t)) * torch.sigmoid(self.U(t))).squeeze(-1)
        a = a.softmax(-1)
        return torch.cat([t.mean(1), (a.unsqueeze(-1) * t).sum(1)], dim=1), a


class Classifier(nn.Module):
    def __init__(self, encoder, n_classes, drop=0.0, head="gap"):
        super().__init__()
        self.encoder = encoder
        self.head_type = head
        d = encoder.dim
        if head == "attn":
            self.pool = TokenAttnPool(d)
            d = 2 * d
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(d, n_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward_features(self, x):
        feats = self.encoder(x)
        if self.head_type == "attn":
            return self.pool(feats[-1])[0]
        return global_pool(feats)

    def forward(self, x):
        return self.fc(self.drop(self.norm(self.forward_features(x))))


class TimmClassifier(nn.Module):
    """Supervised baseline straight from timm / torchvision with a new n_classes head."""

    def __init__(self, name, n_classes, pretrained=True, drop_path=0.1):
        super().__init__()
        tid = BASELINES[name]
        if tid.startswith("tv:"):
            import torchvision
            self.net = torchvision.models.alexnet(weights="IMAGENET1K_V1" if pretrained else None)
            self.net.classifier[-1] = nn.Linear(self.net.classifier[-1].in_features, n_classes)
            self.feat_dim = 4096
        else:
            kw = dict(pretrained=pretrained, num_classes=n_classes)
            if not any(k in tid for k in ("vgg", "alexnet", "mobilenetv2", "densenet")):
                kw["drop_path_rate"] = drop_path
            self.net = timm.create_model(tid, **kw)
            self.feat_dim = self.net.num_features
        self.name = name

    def forward(self, x):
        return self.net(x)

    def forward_features(self, x):
        if hasattr(self.net, "forward_head"):
            return self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        f = self.net.avgpool(self.net.features(x)).flatten(1)
        return self.net.classifier[:-1](f)


def load_encoder_from_ssl(encoder, ckpt_path, key="teacher"):
    """Load encoder weights from an SSL checkpoint (EMA target for BYOL-type methods)."""
    from timm.layers import resize_rel_pos_bias_table
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd.get(key) or sd.get("student") or sd
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    own = encoder.state_dict()
    for k, v in list(enc.items()):
        if k in own and own[k].shape != v.shape and "relative_position_bias_table" in k:
            win = (int(math.isqrt(own[k].shape[0])) + 1) // 2
            enc[k] = resize_rel_pos_bias_table(v, (win, win), own[k].shape)
    return encoder.load_state_dict(enc, strict=False)
