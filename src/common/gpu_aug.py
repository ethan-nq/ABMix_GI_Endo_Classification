"""Batched GPU augmentation and mixing operators.

Every op works on a whole batch of float images in [0, 1], shape (B, 3, H, W),
so a single kernel launch augments the batch (no per-sample CPU work).
"""
import math

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_float(x_u8):
    """(B, H, W, 3) uint8 on any device -> (B, 3, H, W) float in [0, 1] (channels_last)."""
    return x_u8.permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)


def normalize(x):
    m = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    s = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - m) / s


def _affine_grid(b, out_hw, scale, ratio, rot_deg, flip_p, vflip_p, translate, device):
    """Per-sample affine sampling grid implementing RandomResizedCrop + flips + rotation."""
    area = torch.empty(b, device=device).uniform_(*scale)
    logr = torch.empty(b, device=device).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(logr)
    sw = torch.sqrt(area * r).clamp(max=1.0)  # crop width / full width
    sh = torch.sqrt(area / r).clamp(max=1.0)
    # crop centre such that the crop stays inside the image (+ optional extra translation)
    cx = (torch.rand(b, device=device) * 2 - 1) * (1 - sw) + (torch.rand(b, device=device) * 2 - 1) * translate
    cy = (torch.rand(b, device=device) * 2 - 1) * (1 - sh) + (torch.rand(b, device=device) * 2 - 1) * translate
    th = torch.empty(b, device=device).uniform_(-rot_deg, rot_deg) * math.pi / 180
    fx = torch.where(torch.rand(b, device=device) < flip_p, -1.0, 1.0)
    fy = torch.where(torch.rand(b, device=device) < vflip_p, -1.0, 1.0)
    cos, sin = torch.cos(th), torch.sin(th)
    A = torch.zeros(b, 2, 3, device=device)
    A[:, 0, 0] = cos * sw * fx
    A[:, 0, 1] = -sin * sh * fy
    A[:, 1, 0] = sin * sw * fx
    A[:, 1, 1] = cos * sh * fy
    A[:, 0, 2] = cx
    A[:, 1, 2] = cy
    return F.affine_grid(A, (b, 3, out_hw, out_hw), align_corners=False)


def geometric(x, out=224, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3), rot=20.0, flip=0.5, vflip=0.5,
              translate=0.0, masks=None, return_grid=False):
    """RandomResizedCrop + h/v flips + rotation in one grid_sample. Masks follow the same warp."""
    grid = _affine_grid(x.shape[0], out, scale, ratio, rot, flip, vflip, translate, x.device)
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    outs = [y.contiguous(memory_format=torch.channels_last)]
    if masks is not None:
        m = F.grid_sample(masks, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        outs.append(m)
    if return_grid:
        outs.append(grid)
    return outs[0] if len(outs) == 1 else tuple(outs)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def color_jitter(x, brightness=0.25, contrast=0.25, saturation=0.25, hue=0.02, p=0.8):
    """Mild, endoscopy-safe colour jitter (no grayscale / blur, following the ABMix recipe)."""
    b = x.shape[0]
    dev = x.device
    apply = (torch.rand(b, 1, 1, 1, device=dev) < p).float()
    y = x
    bf = 1 + torch.empty(b, 1, 1, 1, device=dev).uniform_(-brightness, brightness)
    y = y * bf
    cf = 1 + torch.empty(b, 1, 1, 1, device=dev).uniform_(-contrast, contrast)
    mean = _gray(y).mean(dim=(2, 3), keepdim=True)
    y = (y - mean) * cf + mean
    sf = 1 + torch.empty(b, 1, 1, 1, device=dev).uniform_(-saturation, saturation)
    g = _gray(y)
    y = (y - g) * sf + g
    if hue > 0:  # rotate chroma in YIQ space (cheap hue shift)
        h = torch.empty(b, device=dev).uniform_(-hue, hue) * 2 * math.pi
        yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
        iyiq = torch.linalg.inv(yiq)
        c, s = torch.cos(h), torch.sin(h)
        R = torch.zeros(b, 3, 3, device=dev)
        R[:, 0, 0] = 1
        R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = c, -s, s, c
        T = iyiq.unsqueeze(0) @ R @ yiq.unsqueeze(0)
        y = torch.einsum("bij,bjhw->bihw", T, y)
    y = y.clamp(0, 1)
    return apply * y + (1 - apply) * x


def ssl_view(x, out=224, scale=(0.25, 1.0)):
    return normalize(color_jitter(geometric(x, out=out, scale=scale)))


# --------------------------------------------------------------------------------------
# Mixing operators. A mixing map M in [0,1]^{B x 1 x H x W} states, per pixel, the share of
# the anchor image; mixup uses a constant map, cutmix a binary box. The same map mixes
# images, dense targets and segmentation masks.
# --------------------------------------------------------------------------------------
def cutmix_map(b, h, w, ratio, device):
    """Binary box maps whose *partner* area equals `ratio` (per sample, shape (B,))."""
    cut = torch.sqrt(ratio.clamp(0, 1))
    ch, cw = (cut * h).round().long(), (cut * w).round().long()
    cy = (torch.rand(b, device=device) * (h - ch + 1).float()).long()
    cx = (torch.rand(b, device=device) * (w - cw + 1).float()).long()
    ys = torch.arange(h, device=device).view(1, h, 1)
    xs = torch.arange(w, device=device).view(1, 1, w)
    inside = (ys >= cy.view(b, 1, 1)) & (ys < (cy + ch).view(b, 1, 1)) & \
             (xs >= cx.view(b, 1, 1)) & (xs < (cx + cw).view(b, 1, 1))
    return (~inside).float().unsqueeze(1)  # 1 = anchor pixel


def mixing_maps(b, h, w, ratio, p_cutmix, device):
    """Return per-sample maps M (B,1,H,W) and the effective anchor share lam (B,)."""
    is_cut = torch.rand(b, device=device) < p_cutmix
    M = (1 - ratio).view(b, 1, 1, 1).expand(b, 1, h, w).clone()
    if is_cut.any():
        M[is_cut] = cutmix_map(int(is_cut.sum()), h, w, ratio[is_cut], device)
    lam = M.mean(dim=(1, 2, 3))
    return M, lam, is_cut


def apply_mix(x, partner_idx, M):
    return M * x + (1 - M) * x[partner_idx]


def balanced_partners(weights, exclude_self=True):
    """Sample one partner per anchor with probability proportional to `weights` (B,)."""
    b = weights.shape[0]
    W = weights.view(1, b).expand(b, b).clone()
    if exclude_self:
        W.fill_diagonal_(0)
    return torch.multinomial(W, 1).squeeze(1)


class AdaptiveRatio:
    """Curriculum on the partner share r = 1 - lambda (the ABMix 'adaptive' schedule).

    u ~ Beta(alpha, alpha); r0 = min(u, 1-u) in [0, 0.5]; r = min(r0, rho(t)).
    direction='up'   : the cap rho(t) grows from rho_min to rho_max over the first `ramp` fraction
                       of training (easy, near-clean views first; strong two-image mixtures later);
    direction='down' : the cap shrinks from rho_max to rho_min (reverse schedule, used in the ablation);
    direction='fixed': rho(t) = rho_max throughout (plain Beta mixing, no curriculum).
    """

    def __init__(self, alpha=1.0, rho_min=0.1, rho_max=0.5, ramp=0.5, adaptive=True, direction="up"):
        self.alpha, self.rho_min, self.rho_max, self.ramp = alpha, rho_min, rho_max, ramp
        self.direction = direction if adaptive else "fixed"

    def cap(self, progress):
        if self.direction == "fixed":
            return self.rho_max
        t = min(1.0, progress / max(self.ramp, 1e-8))
        s = 0.5 * (1 - math.cos(math.pi * t))
        if self.direction == "down":
            s = 1 - s
        return self.rho_min + (self.rho_max - self.rho_min) * s

    def sample(self, b, progress, device):
        beta = torch.distributions.Beta(torch.tensor(self.alpha, device=device), torch.tensor(self.alpha, device=device))
        u = beta.sample((b,))
        r0 = torch.minimum(u, 1 - u)
        return r0.clamp(max=self.cap(progress))
