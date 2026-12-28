#!/usr/bin/env python
"""Attention sampling with latent position AND scale, on a small frozen DINOv3
ConvNeXt trunk.

Latent variables. The attention network outputs one map per scale bin
(SCALES = 0.5, 0.71, 1, 1.41, 2) over the 0.3x view, and a softmax is taken
jointly over (scale, row, column). A Monte Carlo sample (s, i, j) cuts a square
region of side P0*s (P0 = 64 px) centered on cell (i, j) of the full-resolution
image and resizes it to P0 x P0. A sign of side z therefore appears at z/s px;
the scale whose apparent size matches the median training sign (Z_REF = 36 px)
is s* = z / Z_REF.

Feature network. Frozen DINOv3 ConvNeXt-Large stem + the first two stage-1
blocks (theoretical receptive field 52 px, central 95% of the gradient 28 px,
bracketing Z_REF), global average pooling, then a small trainable head
Linear(192 -> 128) + GELU and L2 normalization.

Training. `jumpstart` uses the exact expectation over all (scale, cell) pairs on
640x480 windows; `train` uses N Monte Carlo samples drawn with replacement
(unbiased gradient); `transfer` evaluates a jumpstarted model on uncropped
images.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ats_torch import (ImageLinearTransform, ImagePan, L2Normalize, SampleSoftmax,
                       expected, resize_images, sample)
from ats_torch.ats import multinomial_entropy
from train_mtsd import (DINOV3_CONVNEXT_L, DINOV3_REPO, SpeedLimits, ThreadedLoader,
                        keras_init)
from train_curriculum import sign_center
from jumpstart import Crops, select, split_items

SCALES = (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0)
P0 = 64
RF = 9            # receptive field of the attention convolutions (low-res px)
Z_REF = 36.0      # median training sign side, px at 960x1280


# ----------------------------------------------------------------- networks
class SmallDinoFeatures(nn.Module):
    """Frozen DINOv3 ConvNeXt-L stem + first `n_blocks` stage-1 blocks, then a
    trainable head on the globally pooled 192-d features."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, n_blocks=2, out_dim=128, weights=None, head="spatial", stage2_blocks=0,
                 trunk="dinov3", trunk_weights=None):
        super().__init__()
        self.head_kind = head
        self.trunk_kind = trunk
        if trunk == "yolov8s":
            # COCO-initialized YOLOv8s layers 0-2 (stride 4, 64 ch) or 0-4 (stride 8, 128 ch, the MC-YOLOv8s
            # trunk), matching the stride the DINOv3 configuration would give. YOLO takes images in [0, 1],
            # so the normalization buffers are the identity.
            from mc_yolo import YoloTrunk, COCO
            n_layers = 5 if stage2_blocks else 3
            self.trunk = YoloTrunk(trunk_weights or COCO, frozen=True, n_layers=n_layers).trunk
            for q in self.trunk.parameters():
                q.requires_grad_(False)
            self.trunk.eval()
            self.register_buffer("mean", torch.zeros(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.ones(1, 3, 1, 1), persistent=False)
            dim = 128 if stage2_blocks else 64
            self.trunk_dim = dim
            self._build_head(head, dim, out_dim, stride=8 if stage2_blocks else 4)
            return
        import train_mtsd                    # paths looked up now, so set_dinov3 / --dinov3_* take effect
        repo, weights = train_mtsd.DINOV3_REPO, weights or train_mtsd.DINOV3_CONVNEXT_L
        for p, what, flag in ((os.path.join(repo, "dinov3"), "DINOv3 code", "--dinov3_repo / $DINOV3_REPO"),
                              (weights, "DINOv3 checkpoint", "--dinov3_weights / $DINOV3_WEIGHTS")):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{what} not found at {p}; set {flag}")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from dinov3.models.convnext import ConvNeXt, convnext_sizes
        full = ConvNeXt(**convnext_sizes["large"])
        full.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
        if stage2_blocks:   # stem + all of stage 1 + first stage2_blocks of stage 2 (stride 8, 384 ch)
            self.trunk = nn.Sequential(full.downsample_layers[0], *full.stages[0], full.downsample_layers[1],
                                       *full.stages[1][:stage2_blocks])
        else:
            self.trunk = nn.Sequential(full.downsample_layers[0], *full.stages[0][:n_blocks])
        for q in self.trunk.parameters():
            q.requires_grad_(False)
        self.trunk.eval()
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1), persistent=False)
        dim = convnext_sizes["large"]["dims"][1 if stage2_blocks else 0]
        self.trunk_dim = dim
        self._build_head(head, dim, out_dim, stride=8 if stage2_blocks else 4)

    def _build_head(self, head, dim, out_dim, stride=4):
        if head == "spatial":
            # keeps the spatial arrangement of the trunk map (needed to read digits); the flattened size is
            # measured on a dummy feature map, so trunks of a different stride or width work unchanged
            # (P0/4 for DINOv3 stem+stage 1 and YOLOv8s layers 0-2, P0/8 for the deeper variants)
            convs = [nn.Conv2d(dim, 64, 3, stride=2, padding=1), nn.GELU(),
                     nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(), nn.Flatten()]
            with torch.no_grad():
                nflat = nn.Sequential(*convs)(torch.zeros(1, dim, P0 // stride, P0 // stride)).shape[1]
            self.head = keras_init(nn.Sequential(*convs, nn.Linear(nflat, out_dim), nn.GELU()))
        else:
            self.head = keras_init(nn.Sequential(nn.Linear(dim, out_dim), nn.GELU()))
        self.l2 = L2Normalize()
        self.out_dim = out_dim

    finetune = False          # set_finetune(True): the trunk is trained too (default: frozen)

    def set_finetune(self, on=True, grad_checkpoint=True):
        """Train the DINOv3 trunk as well. The trunk stays in eval mode (LayerNorm only, no
        dropout / drop-path at inference settings); activations are recomputed per trunk
        module in the backward pass (grad_checkpoint) to bound memory."""
        self.finetune, self.grad_checkpoint = bool(on), bool(grad_checkpoint)
        for q in self.trunk.parameters():
            q.requires_grad_(self.finetune)
        return self

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()
        return self

    def pooled(self, x):
        """Trunk part: (n, 3, P0, P0) in [0, 1] -> (n, 192) pooled vector (gap
        head) or the (n, 192, P0/4, P0/4) map in bf16 (spatial head). Without
        gradients unless set_finetune(True)."""
        grad = self.finetune and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = (x - self.mean) / self.std
            if grad and getattr(self, "grad_checkpoint", True):
                from torch.utils.checkpoint import checkpoint
                for m in self.trunk:
                    z = checkpoint(m, z, use_reentrant=False)
            else:
                z = self.trunk(z)
        if self.head_kind == "spatial":
            return z.to(torch.bfloat16)
        return z.float().mean(dim=(2, 3))

    def project(self, z):
        shp = z.shape
        z = z.reshape(-1, *shp[-3:]) if self.head_kind == "spatial" else z.reshape(-1, shp[-1])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            f = self.head(z)
        f = self.l2(f.float())
        return f.reshape(*shp[:-3], -1) if self.head_kind == "spatial" else f.reshape(*shp[:-1], -1)

    def forward(self, x):
        return self.project(self.pooled(x))


def wide_scale_attention_network(n_scales):
    """Same-padded convolutions with pooling in between: receptive field 32 px
    of the 0.3x view (~107 px at full resolution), output stride 8, so the
    network can see a whole sign and judge its size. Cell (i, j) is centered at
    ((i + 0.5) * 8, (j + 0.5) * 8) in the low-resolution view."""
    pad = dict(padding=1)
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, **pad), nn.ReLU(),
        nn.Conv2d(8, 16, 3, **pad), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, **pad), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, **pad), nn.ReLU(),
        nn.Conv2d(32, 32, 3, **pad), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, n_scales, 1),
        SampleSoftmax(squeeze_channels=False, smooth=1e-4),
    )
    return keras_init(net)


class FactorizedScaleAttention(nn.Module):
    """p(scale, i, j) = p(i, j) * p(scale | i, j).

    Position branch: the small valid-conv network (receptive field 9 low-res px,
    8x8 max pooling) that learns sign positions reliably. Scale branch: a wider
    same-padded network (receptive field 32 low-res px, ~107 px at full
    resolution) that sees a whole sign and outputs, per cell, a distribution over
    the scale bins; it is resampled onto the position grid. Keeping the branches
    separate means a bonus on the scale distribution cannot flatten positions.
    """

    def __init__(self, n_scales, smooth=1e-4, scale_floor=0.0, pos_pool=8):
        super().__init__()
        # p(s|ij) = (1 - floor) * q(s|ij) + floor / S keeps every scale sampled, so a
        # scale whose probability has collapsed still receives responsibility and gradient
        self.scale_floor = scale_floor
        self.pos = keras_init(nn.Sequential(
            nn.Conv2d(3, 8, 3), nn.ReLU(),
            nn.Conv2d(8, 16, 3), nn.ReLU(),
            nn.Conv2d(16, 32, 3), nn.ReLU(),
            nn.Conv2d(32, 1, 3),
            nn.MaxPool2d(pos_pool),     # cell stride = pos_pool low-res px (8 -> ~27 px, 4 -> ~13 px)
        ))
        pad = dict(padding=1)
        self.scale = keras_init(nn.Sequential(
            nn.Conv2d(3, 8, 3, **pad), nn.ReLU(),
            nn.Conv2d(8, 16, 3, **pad), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, **pad), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, **pad), nn.ReLU(),
            nn.Conv2d(32, 32, 3, **pad), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, n_scales, 1),
        ))
        self.smooth = smooth

    def forward(self, x_low):
        pos = self.pos(x_low)                                            # (B, 1, h, w)
        B, _, h, w = pos.shape
        sc = F.interpolate(self.scale(x_low), size=(h, w), mode="bilinear", align_corners=False)
        self.last_log_q = torch.log_softmax(sc, dim=1)                   # raw q(s|ij), for the EM loss
        if self.scale_floor > 0:
            ps = (1 - self.scale_floor) * torch.softmax(sc, dim=1) + self.scale_floor / sc.shape[1]
            logits = pos + torch.log(ps)                                  # log p(ij) + log p(s|ij)
        else:
            logits = pos + self.last_log_q
        a = torch.softmax(logits.reshape(B, -1), dim=-1)
        if 0 < self.smooth < 1:
            a = a * (1 - self.smooth) + self.smooth / a.shape[1]
        return a.reshape(B, -1, h, w)


CTX = 3            # index of the 1.41 scale: the 90 px context window for q(s | ij)


class ContextScaleAttention(nn.Module):
    """Two-stage p(s, i, j) = p(i, j) * p(s | i, j, context).

    p(i, j): the same small valid-conv position branch as FactorizedScaleAttention
    (parameter names match, so its weights load). p(s | i, j) is predicted from
    the frozen DINO features (global average) of the 90 px context window
    centered at cell (i, j), so the scale proposal sees the sign at full
    resolution. With Monte Carlo sampling, positions are drawn first and the
    context features are computed only at the N sampled cells.
    """

    def __init__(self, n_scales, smooth=1e-4, scale_floor=0.0, pos_pool=4, feat_dim=192, hidden=64):
        super().__init__()
        self.scale_floor, self.smooth = scale_floor, smooth
        self.pos = keras_init(nn.Sequential(
            nn.Conv2d(3, 8, 3), nn.ReLU(),
            nn.Conv2d(8, 16, 3), nn.ReLU(),
            nn.Conv2d(16, 32, 3), nn.ReLU(),
            nn.Conv2d(32, 1, 3),
            nn.MaxPool2d(pos_pool),
        ))
        self.scale_mlp = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden), nn.GELU(),
                                       nn.Linear(hidden, n_scales))

    def position(self, x_low):
        """p(i, j): (B, 1, h, w), smoothed."""
        pos = self.pos(x_low)
        B, _, h, w = pos.shape
        a = torch.softmax(pos.reshape(B, -1), dim=-1)
        if 0 < self.smooth < 1:
            a = a * (1 - self.smooth) + self.smooth / a.shape[1]
        return a.reshape(B, 1, h, w)

    def log_q(self, ctx_gap):
        """Raw log q(s | context): (..., 192) -> (..., S)."""
        return torch.log_softmax(self.scale_mlp(ctx_gap.float()), dim=-1)

    def floored(self, log_q):
        q = log_q.exp()
        return (1 - self.scale_floor) * q + self.scale_floor / q.shape[-1] if self.scale_floor > 0 else q


def scale_attention_network(n_scales):
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3), nn.ReLU(),
        nn.Conv2d(8, 16, 3), nn.ReLU(),
        nn.Conv2d(16, 32, 3), nn.ReLU(),
        nn.Conv2d(32, n_scales, 3),
        nn.MaxPool2d(8),
        SampleSoftmax(squeeze_channels=False, smooth=1e-4),   # joint over (s, i, j)
    )
    return keras_init(net)


# ----------------------------------------------------------------- geometry
def cell_centers(grid, low_shape, high_shape, device, rf=RF):
    """(h, w, 2) centers (row, col) in high-res pixels of each attention cell;
    same mapping as ats_torch.patches.compute_patch_offsets."""
    g = torch.tensor(grid, dtype=torch.float32, device=device)
    lo = torch.tensor(low_shape, dtype=torch.float32, device=device)
    hi = torch.tensor(high_shape, dtype=torch.float32, device=device)
    scale = hi / lo
    steps = (lo - rf) * scale / g
    r = torch.arange(grid[0], device=device, dtype=torch.float32)
    c = torch.arange(grid[1], device=device, dtype=torch.float32)
    cy = rf / 2 * scale[0] + r * steps[0] + steps[0] / 2
    cx = rf / 2 * scale[1] + c * steps[1] + steps[1] / 2
    return torch.stack(torch.meshgrid(cy, cx, indexing="ij"), -1), steps


def extract_scaled(x, centers, sizes, out=P0):
    """Bilinear crops of side `sizes` centered at `centers`, resized to out x out.
    x (B, C, H, W); centers (B, N, 2) row/col px; sizes (B, N) px. Outside -> 0."""
    B, C, H, W = x.shape
    N = centers.shape[1]
    t = (torch.arange(out, device=x.device, dtype=torch.float32) + 0.5) / out - 0.5
    ys = centers[..., 0, None] + sizes[..., None] * t                # (B, N, out)
    xs = centers[..., 1, None] + sizes[..., None] * t
    gy = (2 * ys / H - 1)[:, :, :, None].expand(B, N, out, out)
    gx = (2 * xs / W - 1)[:, :, None, :].expand(B, N, out, out)
    grid = torch.stack([gx, gy], -1).reshape(B, N * out, out, 2)
    p = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return p.reshape(B, C, N, out, out).permute(0, 2, 1, 3, 4)


# ----------------------------------------------------------------- model
class ScaleATS(nn.Module):
    def __init__(self, n_classes=4, high_shape=(960, 1280), scale=0.3, n_patches=16,
                 replace=True, entropy=1e-4, pan_pixels=100, n_blocks=2, head_dim=128,
                 attention_arch="factorized", objective="ats", scale_floor=0.0, pos_pool=8,
                 trunk="dinov3", trunk_weights=None):
        super().__init__()
        self.high_shape = tuple(high_shape)
        self.low_shape = (int(high_shape[0] * scale), int(high_shape[1] * scale))
        self.linear_transform = ImageLinearTransform()
        self.pan = ImagePan(pixels=pan_pixels, horizontally=True, vertically=True)
        self.attention_arch = attention_arch
        # the feature trunk is built first: the context attention reads its pooled maps, so it must be
        # told their width (192 for DINOv3 stem+stage 1, 64 or 128 for the YOLOv8s layers)
        self.feature = SmallDinoFeatures(n_blocks=n_blocks, out_dim=head_dim, trunk=trunk, trunk_weights=trunk_weights)
        feat_dim = self.feature.trunk_dim
        if attention_arch == "factorized":
            self.attention = FactorizedScaleAttention(len(SCALES), scale_floor=scale_floor, pos_pool=pos_pool)
            self.att_rf = RF         # cells follow the position branch's valid-conv grid
        elif attention_arch == "context":
            self.attention = ContextScaleAttention(len(SCALES), scale_floor=scale_floor, pos_pool=pos_pool, feat_dim=feat_dim)
            self.att_rf = RF
        elif attention_arch == "wide":
            self.attention = wide_scale_attention_network(len(SCALES))
            self.att_rf = 0          # same padding: cells tile the view exactly
        else:
            self.attention = scale_attention_network(len(SCALES))
            self.att_rf = RF
        self.classifier = keras_init(nn.Linear(head_dim, n_classes))
        self.register_buffer("scales", torch.tensor(SCALES), persistent=False)
        self.n_patches = n_patches
        self.replace = replace
        self.entropy = entropy
        # "ats": classify the attention-weighted expectation of patch features.
        # "mixture": p(y|x) = sum_k a_k p(y | patch_k); forward returns log p(y|x).
        self.objective = objective

    def set_high_shape(self, high_shape, scale=0.3):
        self.high_shape = tuple(high_shape)
        self.low_shape = (int(high_shape[0] * scale), int(high_shape[1] * scale))

    def _views(self, x):
        x_high = self.pan(self.linear_transform(x))
        return x_high, resize_images(x_high, self.low_shape)

    def attend(self, x_low, x_high=None, chunk=4096):
        """Joint attention (B, S, h, w). The context architecture needs x_high and
        evaluates the context window at every cell (used for exact evaluation)."""
        if self.attention_arch != "context":
            return self.attention(x_low)
        p = self.attention.position(x_low)                               # (B, 1, h, w)
        B, _, h, w = p.shape
        cc = self.centers(p, x_low.shape[-2:], x_high.shape[-2:])[0].reshape(1, h * w, 2)
        sz = torch.full((1, h * w), P0 * SCALES[CTX], device=x_high.device)
        gaps = []
        for b in range(B):
            g = []
            for k0 in range(0, h * w, chunk):
                pt = extract_scaled(x_high[b:b + 1], cc[:, k0:k0 + chunk], sz[:, k0:k0 + chunk])
                g.append(self.feature.pooled(pt.reshape(-1, 3, P0, P0)).float().mean((-2, -1)))
            gaps.append(torch.cat(g))
        return self._joint_context(p, torch.stack(gaps))                 # gaps (B, hw, 192)

    def _joint_context(self, p, gaps):
        B, _, h, w = p.shape
        lq = self.attention.log_q(gaps).permute(0, 2, 1).reshape(B, -1, h, w)   # (B, S, h, w)
        self.attention.last_log_q = lq
        return p * self.attention.floored(lq.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def attend_image(self, xt):
        """Joint attention for an image batch in [0, 1] (evaluation helper)."""
        x_high, x_low = self._views(xt)
        return self.attend(x_low, x_high)

    def centers(self, att, x_low_shape, x_high_shape):
        return cell_centers(tuple(att.shape[-2:]), x_low_shape, x_high_shape, att.device,
                            rf=self.att_rf)

    def _geometry(self, att, x_low, x_high):
        return self.centers(att, x_low.shape[-2:], x_high.shape[-2:])[0]

    def forward(self, x, n_patches=None):
        """Monte Carlo forward with N samples of (scale, row, col)."""
        N = n_patches or self.n_patches
        x_high, x_low = self._views(x)
        if self.attention_arch == "context":
            return self._forward_context(x_high, x_low, N)
        att = self.attend(x_low)
        B = att.shape[0]
        samples, sa = sample(N, att, replace=self.replace)              # (B, N, 3)
        cc = self._geometry(att, x_low, x_high)
        centers = cc[samples[..., 1], samples[..., 2]]                  # (B, N, 2)
        sizes = P0 * self.scales[samples[..., 0]]
        patches = extract_scaled(x_high, centers, sizes)
        feats = self.feature(patches.reshape(B * N, 3, P0, P0)).reshape(B, N, -1)
        reg = multinomial_entropy(att, self.entropy) if self.entropy else att.new_zeros(())
        if self.objective == "mixture":
            probs = torch.softmax(self.classifier(feats), dim=-1)          # p(y | patch_n)
            P = expected(sa, probs, replace=self.replace)                   # MC estimate of p(y | x)
            self._mc = (samples, sa, probs)
            return torch.log(P.clamp_min(1e-7)), att, samples, reg
        out = expected(sa, feats, replace=self.replace)
        return self.classifier(out), att, samples, reg

    def _forward_context(self, x_high, x_low, N):
        """Two-stage sampling: (i, j) ~ p(i, j) with replacement, then the context
        window's features give q(s | i, j) and s ~ floored q. The sampled joint
        probability a_n = p(i_n, j_n) q(s_n | i_n, j_n) carries the gradient."""
        p = self.attention.position(x_low)                               # (B, 1, h, w)
        B, _, h, w = p.shape
        ij, sp = sample(N, p[:, 0], replace=True)                        # (B, N, 2), (B, N)
        cc = self._geometry(p, x_low, x_high)
        centers = cc[ij[..., 0], ij[..., 1]]                             # (B, N, 2)
        ctx = extract_scaled(x_high, centers, torch.full((B, N), P0 * SCALES[CTX], device=x_high.device))
        ctx_maps = self.feature.pooled(ctx.reshape(B * N, 3, P0, P0))
        lq = self.attention.log_q(ctx_maps.float().mean((-2, -1)).reshape(B, N, -1))   # (B, N, S)
        qf = self.attention.floored(lq)
        s_idx = torch.multinomial(qf.detach().reshape(B * N, -1), 1).reshape(B, N)
        sa = sp * qf.gather(2, s_idx[..., None])[..., 0]                 # a_n, differentiable
        self._mc_lq = lq.gather(2, s_idx[..., None])[..., 0]             # raw log q at the samples (EM)
        sizes = P0 * self.scales[s_idx]
        patches = extract_scaled(x_high, centers, sizes)
        maps = self.feature.pooled(patches.reshape(B * N, 3, P0, P0))
        reuse = (s_idx.reshape(-1) == CTX)                               # context window already computed
        maps = torch.where(reuse.view(-1, 1, 1, 1), ctx_maps, maps)
        feats = self.feature.project(maps).reshape(B, N, -1)
        samples = torch.cat([s_idx[..., None], ij], -1)                  # (B, N, 3) = (s, i, j)
        reg = multinomial_entropy(p, self.entropy) if self.entropy else p.new_zeros(())
        probs = torch.softmax(self.classifier(feats), dim=-1)
        if self.objective == "mixture":
            P = expected(sa, probs, replace=True)
            self._mc = (samples, sa, probs)
            return torch.log(P.clamp_min(1e-7)), p, samples, reg
        out = expected(sa, feats, replace=True)
        return self.classifier(out), p, samples, reg

    def forward_full(self, x, chunk=4096):
        """Exact expectation over every (scale, cell): trunk without gradient,
        head and attention with gradient."""
        x_high, x_low = self._views(x)
        if self.attention_arch == "context":
            p_ij = self.attention.position(x_low)
            B, _, h, w = p_ij.shape; S = len(SCALES)
            att = p_ij                                                   # geometry only until q is known
        else:
            att = self.attend(x_low)
            B, S, h, w = att.shape
        cc = self._geometry(att, x_low, x_high)                          # (h, w, 2)
        centers = cc.reshape(1, 1, h * w, 2).expand(1, S, h * w, 2).reshape(1, S * h * w, 2)
        sizes = (P0 * self.scales).view(1, S, 1).expand(1, S, h * w).reshape(1, S * h * w)
        K = S * h * w
        pooled = []
        for b in range(B):
            zs = []
            for k0 in range(0, K, chunk):
                p = extract_scaled(x_high[b:b + 1], centers[:, k0:k0 + chunk],
                                   sizes[:, k0:k0 + chunk])
                zs.append(self.feature.pooled(p.reshape(-1, 3, P0, P0)))
            pooled.append(torch.cat(zs))
        z = torch.stack(pooled)                                          # (B, K, 192)
        if self.attention_arch == "context":                             # q from the 1.41 windows
            gaps = z[:, CTX * h * w:(CTX + 1) * h * w].float().mean((-2, -1))
            att = self._joint_context(p_ij, gaps)
        f = self.feature.project(z)                                      # (B, K, D)
        reg = multinomial_entropy(att, self.entropy) if self.entropy else att.new_zeros(())
        if self.objective == "mixture":
            probs = torch.softmax(self.classifier(f), dim=-1)              # (B, K, C)
            P = (att.reshape(B, K, 1) * probs).sum(1)
            self._full_probs = probs
            return torch.log(P.clamp_min(1e-7)), att, reg
        out = (att.reshape(B, K, 1) * f).sum(1)
        return self.classifier(out), att, reg


def scale_conditional_entropy(att, eps=1e-12):
    """E_{p(i,j)}[ H(s | i,j) ] for a joint attention (B, S, h, w), per image."""
    pij = att.sum(1, keepdim=True)                                       # (B, 1, h, w)
    ps = att / (pij + eps)
    h = -(ps * torch.log(ps + eps)).sum(1)                               # (B, h, w)
    return (pij[:, 0] * h).sum((1, 2))


def scale_em_loss(model, att, y, full):
    """EM M-step for the scale branch: -sum_{s,ij} r(s,ij) log q(s|ij), per image.

    r is the posterior over (s, i, j) given the label under the (floored) prior a,
    held fixed; q is the raw scale softmax.  d/dz_{s,ij} = r(ij) (q(s|ij) - r(s|ij)),
    which does not vanish when q(s|ij) -> 0, unlike the gradient through the
    floored mixture weights.  Without the floor this equals the scale-logit part
    of the exact mixture gradient.
    """
    if not full and model.attention_arch == "context":
        samples, sa, probs = model._mc
        B = probs.shape[0]
        py = probs.detach().gather(2, y.view(B, 1, 1).expand(B, samples.shape[1], 1))[..., 0]
        r = py / py.sum(1, keepdim=True).clamp_min(1e-12)
        return -(r * model._mc_lq).sum(1)                                # log q at the sampled (s, ij)
    log_q = model.attention.last_log_q                                   # (B, S, h, w)
    B, S, h, w = log_q.shape
    if full:
        py = model._full_probs.detach().gather(2, y.view(B, 1, 1).expand(B, S * h * w, 1))[..., 0]
        r = att.detach().reshape(B, -1) * py
        r = r / r.sum(1, keepdim=True).clamp_min(1e-12)
        return -(r * log_q.reshape(B, -1)).sum(1)
    samples, sa, probs = model._mc                                       # with replacement: samples ~ a
    py = probs.detach().gather(2, y.view(B, 1, 1).expand(B, samples.shape[1], 1))[..., 0]
    r = py / py.sum(1, keepdim=True).clamp_min(1e-12)                    # self-normalized posterior weights
    bi = torch.arange(B, device=y.device).view(B, 1)
    lq = log_q[bi, samples[..., 0], samples[..., 1], samples[..., 2]]    # (B, N)
    return -(r * lq).sum(1)


class IndexedCrops:
    """Wraps a crop dataset so the loader yields (image, index); labels and the
    per-sample sign geometry are then recovered from the (deterministic) crop
    parameters for the current epoch."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][0], i


def canonical_scale_loss(model, att, idx, ds, dev, pos_tol=0.75, neg_oct=1.0, max_pos_oct=0.75):
    """Canonical-size auxiliary loss on per-patch predictions (jumpstart only).

    At the cells within pos_tol cell steps of the sign center: the scale bin whose
    window matches the sign (s * Z_REF closest to the sign size, within
    max_pos_oct octaves) is trained toward the true class; scales at least
    neg_oct octaves off are trained toward EMPTY (the sign is cut off or too
    small in that window); scales in between are ignored. Box sizes enter only
    here; at inference the scale remains a sampled latent.
    """
    probs = model._full_probs                                            # (B, K, C), K = (S, h, w)
    B, S, h, w = att.shape
    cc, steps = model.centers(att, model.low_shape, model.high_shape)    # (h, w, 2)
    logs = torch.log(torch.tensor(SCALES, device=dev)) / math.log(2)
    terms = []
    for b in range(B):
        i = int(idx[b]); c = ds.crop_center(i)
        if c is None:
            continue
        dy, dx = getattr(model.pan, "last_shift", [(0, 0)] * B)[b]    # random pan applied in _views
        c = (c[0] + dy, c[1] + dx)
        z = ds.sign_size(i)
        d = (cc - torch.tensor(c, device=dev, dtype=torch.float32)).abs()
        near = ((d[..., 0] <= pos_tol * steps[0]) & (d[..., 1] <= pos_tol * steps[1])).reshape(-1)
        if not near.any():
            continue
        rho = logs - math.log2(z / Z_REF)                                # octaves from the matched scale
        lp = torch.log(probs[b].reshape(S, h * w, -1)[:, near].clamp_min(1e-7))  # (S, n, C)
        k = int(rho.abs().argmin())
        y = ds._items[i]["label"]
        if abs(float(rho[k])) <= max_pos_oct:
            terms.append(-lp[k, :, y])
        neg = (rho.abs() >= neg_oct).nonzero().flatten()
        if len(neg):
            terms.append(-lp[neg, :, 0].reshape(-1))
    if not terms:
        return att.new_zeros(())
    return torch.cat(terms).mean()


def label_loss(model, out, y):
    """Per-example loss: cross-entropy on logits (ats) or -log p(y|x) (mixture)."""
    if model.objective == "mixture":
        return F.nll_loss(out, y, reduction="none")
    return F.cross_entropy(out, y, reduction="none")


# ----------------------------------------------------------------- metrics
def ideal_scale(z):
    return float(np.clip(z / Z_REF, SCALES[0], SCALES[-1]))


@torch.no_grad()
def localization(model, images, centers, sizes, device, n_patches=16, draws=2):
    """For signal images: does the attention peak sit on the sign (within one
    cell step) and at the right scale (within one bin, i.e. |log2(s/s*)| <= 0.5)?
    Also the fraction of the N Monte Carlo samples that do both, and the
    attention mass on the sign position (all scales) and at the right scale."""
    model.eval()
    res = {"pos_hit": [], "scale_ok": [], "joint_hit": [], "pos_mass": [],
           "joint_mass": [], "sample_joint": []}
    log_s = torch.log2(model.scales)
    for x, c, z in zip(images, centers, sizes):
        xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(device).float() / 255.0
        x_low = resize_images(xt, model.low_shape)
        att = model.attend_image(xt)[0]                                  # (S, h, w)
        cc, steps = model.centers(att, x_low.shape[-2:], xt.shape[-2:])
        d = (cc - torch.tensor(c, device=device)).abs()
        near = (d[..., 0] <= steps[0]) & (d[..., 1] <= steps[1])         # (h, w)
        sok = (log_s - math.log2(ideal_scale(z))).abs() <= 0.5 + 1e-6    # (S,)
        S, h, w = att.shape
        k = int(att.argmax())
        s_, i_, j_ = k // (h * w), (k % (h * w)) // w, k % w
        res["pos_hit"].append(bool(near[i_, j_]))
        res["scale_ok"].append(bool(sok[s_]))
        res["joint_hit"].append(bool(near[i_, j_] and sok[s_]))
        res["pos_mass"].append(float(att[:, near].sum()))
        res["joint_mass"].append(float(att[sok][:, near].sum()))
        flat = att.reshape(-1)
        hits = 0
        for _ in range(draws):
            idx = torch.multinomial(flat, n_patches, replacement=True)
            s2, i2, j2 = idx // (h * w), (idx % (h * w)) // w, idx % w
            hits += (near[i2, j2] & sok[s2]).float().mean().item()
        res["sample_joint"].append(hits / draws)
    model.train()
    return {k: float(np.mean(v)) for k, v in res.items()}


# ----------------------------------------------------------------- zoom crops
class ZoomCrops:
    """640x480 training windows with a random zoom, so that apparent sign sizes
    cover the range the scale latent spans.

    For a signal image with sign side z, a target apparent size z' is drawn
    log-uniformly in [zmin, zmax]; the zoom is r = z'/z (clipped so the source
    window, of size 480/r x 640/r, fits inside the 960x1280 image). A source
    window containing the whole sign is placed at random and resized to
    480x640. Background images get a log-uniform zoom in [0.5, 2]. Draws are a
    deterministic function of (seed, item, epoch); evaluation sets use a fixed
    epoch so their windows never change.
    """

    CROP_H, CROP_W = 480, 640

    def __init__(self, root, items, high_shape, train=True, seed=0, zmin=18.0, zmax=72.0):
        self._root, self._items = root, items
        self._H, self._W = high_shape
        self._train, self._seed, self._epoch = train, seed, 0
        self._zmin, self._zmax = zmin, zmax
        self.centers = [sign_center(it["key"], it["label"], self._H, self._W)
                        if it["label"] > 0 else None for it in items]

    def __len__(self):
        return len(self._items)

    def set_epoch(self, e):
        self._epoch = e

    def params(self, i):
        rng = np.random.RandomState((self._seed * 1_000_003 + i * 7919 +
                                     (self._epoch * 104729 if self._train else 0)) % (2 ** 31))
        it, c = self._items[i], self.centers[i]
        r_min = max(self.CROP_H / self._H, self.CROP_W / self._W)           # window fits the image
        if c is None:
            r = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        else:
            zt = float(np.exp(rng.uniform(np.log(self._zmin), np.log(self._zmax))))
            r = zt / it["sign_px"]
        r = float(np.clip(r, r_min, 4.0))
        wh, ww = self.CROP_H / r, self.CROP_W / r
        if c is None:
            y0 = rng.uniform(0, self._H - wh); x0 = rng.uniform(0, self._W - ww)
        else:
            half = it["sign_px"] / 2 + 2
            ylo, yhi = max(0.0, c[0] + half - wh), min(self._H - wh, c[0] - half)
            xlo, xhi = max(0.0, c[1] + half - ww), min(self._W - ww, c[1] - half)
            y0 = rng.uniform(ylo, max(ylo, yhi)); x0 = rng.uniform(xlo, max(xlo, xhi))
            y0 = float(np.clip(y0, 0, self._H - wh)); x0 = float(np.clip(x0, 0, self._W - ww))
        return r, y0, x0, wh, ww

    def crop_center(self, i):
        if self.centers[i] is None:
            return None
        r, y0, x0, _, _ = self.params(i)
        c = self.centers[i]
        return ((c[0] - y0) * r, (c[1] - x0) * r)

    def sign_size(self, i):
        r = self.params(i)[0]
        return self._items[i]["sign_px"] * r

    def __getitem__(self, i):
        r, y0, x0, wh, ww = self.params(i)
        with Image.open(os.path.join(self._root, self._items[i]["key"] + ".jpg")) as im:
            im = im.convert("RGB").crop((x0, y0, x0 + ww, y0 + wh))
            im = im.resize((self.CROP_W, self.CROP_H), Image.BILINEAR)
            return np.asarray(im, dtype=np.uint8), self._items[i]["label"]


# ----------------------------------------------------------------- helpers
def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def crop_localization_inputs(crops):
    xs, cs, zs = [], [], []
    for i in range(len(crops)):
        if crops.centers[i] is None:
            continue
        x, _ = crops[i]
        z = crops.sign_size(i) if hasattr(crops, "sign_size") else crops._items[i]["sign_px"]
        xs.append(x); cs.append(crops.crop_center(i)); zs.append(z)
    return xs, cs, zs


def full_localization_inputs(root, items, H=960, W=1280):
    xs, cs, zs = [], [], []
    for it in items:
        if it["label"] == 0:
            continue
        c = sign_center(it["key"], it["label"], H, W)
        if c is None:
            continue
        xs.append(load_rgb(os.path.join(root, it["key"] + ".jpg"))); cs.append(c); zs.append(it["sign_px"])
    return xs, cs, zs


def fmt(m):
    return (f"pos {m['pos_hit']:.2f}  scale {m['scale_ok']:.2f}  joint {m['joint_hit']:.2f}  "
            f"samples-on-sign {m['sample_joint']:.2f}  mass pos {m['pos_mass']:.2f} joint {m['joint_mass']:.2f}")


def classify(model, xs, ys, device, full=False, batch=8, draws=1):
    model.eval()
    errs, losses = [], []
    with torch.no_grad():
        for d in range(draws):
            torch.manual_seed(1000 + d)
            logits = []
            for s in range(0, len(xs), batch):
                x = torch.from_numpy(np.stack(xs[s:s + batch])).permute(0, 3, 1, 2).to(device).float() / 255.0
                logits.append(model.forward_full(x)[0] if full else model(x)[0])
            logits = torch.cat(logits); y = torch.tensor(ys, device=device)
            losses.append(F.cross_entropy(logits, y).item())
            errs.append((logits.argmax(1) != y).float().mean().item())
    model.train()
    return float(np.mean(errs)), float(np.mean(losses))


# ----------------------------------------------------------------- commands
def cmd_jumpstart(args, dev):
    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    tr_items, ho_items = split_items(args, full)
    C = ZoomCrops if args.zoom else Crops
    train = C(root, tr_items, full.high_shape, train=True, seed=args.seed)
    train_eval = C(root, tr_items, full.high_shape, train=False, seed=args.seed)
    held = C(root, ho_items, full.high_shape, train=False, seed=12345)
    loc_tr, loc_ho = crop_localization_inputs(train_eval), crop_localization_inputs(held)
    ho_x = [held[i][0] for i in range(len(held))]; ho_y = [held[i][1] for i in range(len(held))]

    model = ScaleATS(len(full.classes), high_shape=(480, 640), n_patches=args.n_patches,
                     entropy=args.regularizer_strength, pan_pixels=args.pan_pixels,
                     attention_arch=args.attention_arch, objective=args.objective,
                     scale_floor=args.scale_floor, pos_pool=args.pos_pool,
                     trunk=getattr(args, 'trunk', 'dinov3'), trunk_weights=getattr(args, 'trunk_weights', None)).to(dev)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=dev), strict=False)
        print(f"initialized from {args.init}; new: {sorted(set(k.split('.')[1] for k in missing))} "
              f"dropped: {sorted(set(k.split('.')[1] for k in unexpected))}", flush=True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loader = ThreadedLoader(IndexedCrops(train), args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
    labels = torch.tensor([it["label"] for it in train._items], device=dev)
    out = os.path.join(args.output, f"seed{args.seed}"); os.makedirs(out, exist_ok=True)
    print(f"train {len(train)} windows, held-out {len(held)}; scales {[round(s, 2) for s in SCALES]}",
          flush=True)
    history = []
    for epoch in range(args.epochs):
        train.set_epoch(epoch); t0 = time.time()
        tot = cor = n = ent = nb = 0.0
        for x, idx in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0; y = labels[idx.to(dev)]
            logits, att, reg = model.forward_full(x)
            ce = label_loss(model, logits, y).mean()
            lam = args.scale_warmup_weight * max(0.0, 1.0 - epoch / max(1, args.scale_warmup_epochs))
            bonus = lam * scale_conditional_entropy(att).mean() if lam > 0 else 0.0
            em = args.scale_em * scale_em_loss(model, att, y, full=True).mean() if args.scale_em > 0 else 0.0
            canon = (args.canonical * canonical_scale_loss(model, att, idx, train, dev)
                     if args.canonical > 0 else 0.0)
            opt.zero_grad(set_to_none=True); (ce + reg - bonus + em + canon).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot += ce.item() * len(y); cor += (logits.argmax(1) == y).sum().item(); n += len(y)
            a = att.detach().reshape(att.shape[0], -1)
            ent += (-(a * torch.log(a + 1e-12)).sum(1)).mean().item(); nb += 1
        rec = {"epoch": epoch, "train_loss": tot / n, "train_error": 1 - cor / n,
               "attention_entropy": ent / nb, "seconds": time.time() - t0}
        msg = (f"epoch {epoch:4d}  loss {rec['train_loss']:.4f}  err {rec['train_error']:.3f}  "
               f"H(att) {rec['attention_entropy']:.3f}  {rec['seconds']:.1f}s")
        if epoch % args.eval_every == args.eval_every - 1 or epoch == args.epochs - 1:
            rec["loc_train"] = localization(model, *loc_tr, dev, args.n_patches)
            rec["loc_held"] = localization(model, *loc_ho, dev, args.n_patches)
            rec["held_error"], rec["held_loss"] = classify(model, ho_x, ho_y, dev, full=True)
            msg += (f"\n      train: {fmt(rec['loc_train'])}\n      held:  {fmt(rec['loc_held'])}"
                    f"  | held_err {rec['held_error']:.3f}")
        history.append(rec); print(msg, flush=True)
        json.dump({"args": vars(args), "history": history}, open(os.path.join(out, "history.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(out, "weights.pt"))
    print("DONE", flush=True)


def cmd_transfer(args, dev):
    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    model = ScaleATS(4, high_shape=(960, 1280), n_patches=args.n_patches,
                     attention_arch=args.attention_arch, objective=args.objective,
                     scale_floor=args.scale_floor, pos_pool=args.pos_pool,
                     trunk=getattr(args, 'trunk', 'dinov3'), trunk_weights=getattr(args, 'trunk_weights', None)).to(dev)
    model.load_state_dict(torch.load(args.init, map_location=dev))
    result = {}
    for name, ranks, bg in [("train_400", (0, 100), 0), ("held_120", (100, 130), 100)]:
        items = select(full, ranks, per_class_bg_offset=bg)
        xs = [load_rgb(os.path.join(root, it["key"] + ".jpg")) for it in items]
        ys = [it["label"] for it in items]
        r = {"loc": localization(model, *full_localization_inputs(root, items), dev, args.n_patches)}
        r["mc_error"], r["mc_loss"] = classify(model, xs, ys, dev, draws=3)
        r["full_error"], r["full_loss"] = classify(model, xs, ys, dev, full=True, batch=2)
        result[name] = r
        print(f"\n{name} ({len(items)} uncropped 960x1280 images)\n  {fmt(r['loc'])}\n"
              f"  MC-{args.n_patches} (with replacement): loss {r['mc_loss']:.4f} error {r['mc_error']:.3f}\n"
              f"  all {len(SCALES)} scales x cells exact:  loss {r['full_loss']:.4f} error {r['full_error']:.3f}",
              flush=True)
    if args.output:
        json.dump(result, open(args.output, "w"), indent=1)


def cmd_train(args, dev):
    full = SpeedLimits(args.data, args.dataset_json, "train")
    model = ScaleATS(len(full.classes), high_shape=full.high_shape, n_patches=args.n_patches,
                     replace=True, entropy=args.regularizer_strength, pan_pixels=args.pan_pixels,
                     attention_arch=args.attention_arch, objective=args.objective,
                     scale_floor=args.scale_floor, pos_pool=args.pos_pool,
                     trunk=getattr(args, 'trunk', 'dinov3'), trunk_weights=getattr(args, 'trunk_weights', None)).to(dev)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=dev), strict=False)
        print(f"initialized from {args.init}; new: {sorted(set(k.split('.')[1] for k in missing))} "
              f"dropped: {sorted(set(k.split('.')[1] for k in unexpected))}", flush=True)
    print(f"{args.n_patches} Monte Carlo samples of (scale, row, col) per image, with replacement",
          flush=True)
    out = os.path.join(args.output, "stage_all"); os.makedirs(out, exist_ok=True)
    loader = ThreadedLoader(full, args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
    freq = full.class_frequencies
    cw = torch.tensor((1.0 / len(freq)) / freq, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    root = os.path.join(args.data, "train")
    mon = full_localization_inputs(root, [it for it in full._items if it["label"] > 0][:args.monitor_images])
    print(f"before: {fmt(localization(model, *mon, dev, args.n_patches))}", flush=True)
    history = []
    for epoch in range(args.epochs):
        t0 = time.time(); tot = cor = n = ent = nb = 0.0
        for x, y in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0; y = y.to(dev)
            logits, att, _, reg = model(x)
            ce = (label_loss(model, logits, y) * cw[y]).mean()
            em = (args.scale_em * (scale_em_loss(model, att, y, full=False) * cw[y]).mean()
                  if args.scale_em > 0 else 0.0)
            opt.zero_grad(set_to_none=True); (ce + reg + em).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot += ce.item() * len(y); cor += (logits.argmax(1) == y).sum().item(); n += len(y)
            a = att.detach().reshape(att.shape[0], -1)
            ent += (-(a * torch.log(a + 1e-12)).sum(1)).mean().item(); nb += 1
        rec = {"epoch": epoch, "train_loss": tot / n, "train_error": 1 - cor / n,
               "attention_entropy": ent / nb, "seconds": time.time() - t0}
        msg = (f"epoch {epoch:4d}  train_loss {rec['train_loss']:.4f}  train_err {rec['train_error']:.4f}  "
               f"H(att) {rec['attention_entropy']:.3f}  {rec['seconds']:.1f}s")
        if args.monitor_every and (epoch + 1) % args.monitor_every == 0:
            rec["loc"] = localization(model, *mon, dev, args.n_patches)
            msg += f"\n      {fmt(rec['loc'])}"
        history.append(rec); print(msg, flush=True)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(out, "weights_latest.pt"))
            if args.keep_checkpoints:
                torch.save(model.state_dict(), os.path.join(out, f"weights_e{epoch + 1:03d}.pt"))
            json.dump({"epochs_done": epoch + 1, "history": history},
                      open(os.path.join(out, "history_partial.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(out, "weights.pt"))
    json.dump({"args": vars(args), "history": history}, open(os.path.join(out, "history.json"), "w"), indent=1)
    summary = {"train_loss": history[-1]["train_loss"], "train_error": history[-1]["train_error"]}
    if args.evaluate_test:
        test = SpeedLimits(args.data, args.dataset_json, "val")
        troot = os.path.join(args.data, "val")
        xs = [load_rgb(os.path.join(troot, it["key"] + ".jpg")) for it in test._items]
        ys = [it["label"] for it in test._items]
        err, loss = classify(model, xs, ys, dev)
        loc = localization(model, *full_localization_inputs(troot, test._items), dev, args.n_patches)
        summary["test"] = {"test_error": err, "test_loss": loss, "loc": loc}
        print(f"\nTEST error {err:.4f}  loss {loss:.4f}\n  {fmt(loc)}", flush=True)
    json.dump(summary, open(os.path.join(args.output, "summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["jumpstart", "transfer", "train"])
    ap.add_argument("--data", default="data/mtsd_sl_1280")
    ap.add_argument("--dataset_json", default="mtsd_speedlimits.json")
    ap.add_argument("--output", default="runs/scale")
    ap.add_argument("--init", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_patches", type=int, default=16)
    ap.add_argument("--regularizer_strength", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--monitor_every", type=int, default=10)
    ap.add_argument("--monitor_images", type=int, default=300)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--keep_checkpoints", action="store_true",
                    help="train: also keep weights_eNNN.pt at every save (for held-out checkpoint selection)")
    ap.add_argument("--evaluate_test", action="store_true")
    ap.add_argument("--attention_arch", default="factorized", choices=["factorized", "context", "wide", "small"])
    ap.add_argument("--objective", default="ats", choices=["ats", "mixture"])
    ap.add_argument("--trunk", default="dinov3", choices=["dinov3", "yolov8s"],
                    help="frozen feature trunk: DINOv3 ConvNeXt-L, or the COCO-initialized YOLOv8s layers of MC-YOLOv8s")
    ap.add_argument("--trunk_weights", default=None, help="checkpoint the trunk is loaded from (YOLO: weights/yolo/yolov8s.pt)")
    ap.add_argument("--scale_floor", type=float, default=0.0,
                    help="mix p(scale | position) with uniform by this weight")
    ap.add_argument("--pos_pool", type=int, default=8,
                    help="factorized attention: position-branch max-pool (cell stride in low-res px)")
    ap.add_argument("--pan_pixels", type=int, default=6,
                    help="random translation augmentation (px); ~half a 13 px cell is enough since crops are already randomized")
    ap.add_argument("--canonical", type=float, default=0.0,
                    help="jumpstart: weight of the canonical-size per-patch loss (uses box sizes)")
    ap.add_argument("--scale_em", type=float, default=0.0,
                    help="weight of the EM loss on q(scale | position) (mixture objective, factorized)")
    ap.add_argument("--scale_warmup_weight", type=float, default=0.1,
                    help="jumpstart: weight of the E[H(scale | position)] bonus at epoch 0")
    ap.add_argument("--scale_warmup_epochs", type=int, default=30)
    ap.add_argument("--zoom", action="store_true",
                    help="jumpstart: zoom crops so apparent sign sizes span 18-72 px")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda"
    {"jumpstart": cmd_jumpstart, "transfer": cmd_transfer, "train": cmd_train}[args.command](args, dev)


if __name__ == "__main__":
    main()
