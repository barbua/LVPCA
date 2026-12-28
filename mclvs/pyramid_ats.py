#!/usr/bin/env python
"""Monte Carlo attention with position and scale latents on a dense DINOv3 pyramid.

Scale convention. A scale level is an image resize factor f in
LEVELS = (2, 1.41, 1, 0.71, 0.5); level k reads a window of 64/f px of the
original image (32 / 45 / 64 / 90 / 128 px), which is 64 px after resizing.
Index k matches scale_ats.SCALES (window factor s = 1/f), so Z_REF and the
canonical-size rule carry over.

Architecture.
  * Frozen DINOv3 ConvNeXt-L stem + 2 stage-1 blocks run on the whole image at
    f = 1, 0.71, 0.5 (DENSE levels), each padded by 32 px of zeros, giving
    192-channel maps at stride 4.
  * Position p(i, j) on an 8 px grid: the three dense maps are bilinearly
    sampled at the grid centers, concatenated (576 ch) and passed through a
    small conv head.
  * Scale q(k | i, j): MLP on the 3x3-averaged fused features at the cell;
    sampled per position sample (floored by eps).
  * Patch head: the 64 px-window head (Conv3x3 s2, Conv3x3 s2, Linear) written
    as an equivalent dilated fully convolutional head, so on a dense map it
    gives the window output at every feature pixel. For f = 2 and 1.41 (SPARSE
    levels) the trunk runs only on a 112 px (resized) patch around each sample
    position and the head output at its center is read.
  * Mixture objective p(y|x) = sum a(k, i, j) p(y | window), estimated with N
    samples drawn with replacement (ats_torch.expected).
Augmentation: random crop-and-resize (no image pan) + photometric jitter.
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
from ats_torch import ImageLinearTransform, L2Normalize, expected, sample
from ats_torch.ats import multinomial_entropy
from train_mtsd import SpeedLimits, ThreadedLoader, keras_init
from train_curriculum import sign_center
from jumpstart import select
from scale_ats import (SCALES, Z_REF, SmallDinoFeatures, ZoomCrops, IndexedCrops, extract_scaled,
                       load_rgb)

LEVELS = tuple(1.0 / s for s in SCALES)          # (2, 1.41, 1, 0.71, 0.5)
DENSE = (2, 3, 4)                                 # whole-image feature maps
SPARSE = (0, 1)                                   # patches at the samples only
PAD = 32                                          # zero padding of each dense level (resized px)
GRID = 8                                          # position cell stride (original px)
SP = 112                                          # sparse patch side (resized px): 64 + 2 x 24 margin
SP_IDX = (SP // 4 - 16) // 2                      # head-output index of the patch center (= 6)
FEAT = 192


# ----------------------------------------------------------------- modules
class AtrousHead(nn.Module):
    """The 64 px-window spatial head as a dense, dilated conv net.

    Windowed head on a 16x16 trunk map: Conv3x3 s2 p1 -> GELU -> Conv3x3 s2 p1
    -> GELU -> Flatten(64x4x4) -> Linear -> GELU. Removing the strides and
    dilating the later layers (1, 2, 4) evaluates it for every window offset:
    output index a is the window covering feature pixels a..a+15. Window-edge
    zero padding is replaced by real neighbors (context)."""

    def __init__(self, dim=FEAT, out_dim=128):
        super().__init__()
        self.c1 = nn.Conv2d(dim, 64, 3, padding=1)
        self.c2 = nn.Conv2d(64, 64, 3, padding=2, dilation=2)
        self.c3 = nn.Conv2d(64, out_dim, 4, dilation=4)

    def forward(self, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            h = F.gelu(self.c1(z))
            h = F.gelu(self.c2(h))
            h = F.gelu(self.c3(h))
        return h.float()                                   # (B, D, h-12, w-12)

    @torch.no_grad()
    def load_from_spatial(self, seq):
        """Copy weights of the windowed head (SmallDinoFeatures.head)."""
        self.c1.weight.copy_(seq[0].weight); self.c1.bias.copy_(seq[0].bias)
        self.c2.weight.copy_(seq[2].weight); self.c2.bias.copy_(seq[2].bias)
        lin = seq[5]
        self.c3.weight.copy_(lin.weight.view(lin.out_features, 64, 4, 4)); self.c3.bias.copy_(lin.bias)


class AtrousHead8(nn.Module):
    """8x8-window head for stride-8 maps as a dense, dilated conv net.

    Windowed head: Conv3x3 s2 p1 (C->64) -> GELU -> Conv3x3 s1 p1 -> GELU ->
    Flatten(64x4x4) -> Linear -> GELU. Dense equivalent: c1 3x3 (dilation 1),
    c2 3x3 dilation 2, c3 4x4 dilation 2; output index a = window over feature
    pixels a..a+7."""

    def __init__(self, dim=384, out_dim=128):
        super().__init__()
        self.c1 = nn.Conv2d(dim, 64, 3, padding=1)
        self.c2 = nn.Conv2d(64, 64, 3, padding=2, dilation=2)
        self.c3 = nn.Conv2d(64, out_dim, 4, dilation=2)
        self.load_from_spatial(windowed_head8(dim, out_dim))

    def forward(self, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            h = F.gelu(self.c1(z))
            h = F.gelu(self.c2(h))
            h = F.gelu(self.c3(h))
        return h.float()                                   # (B, D, h-6, w-6)

    @torch.no_grad()
    def load_from_spatial(self, seq):
        self.c1.weight.copy_(seq[0].weight); self.c1.bias.copy_(seq[0].bias)
        self.c2.weight.copy_(seq[2].weight); self.c2.bias.copy_(seq[2].bias)
        lin = seq[5]
        self.c3.weight.copy_(lin.weight.view(lin.out_features, 64, 4, 4)); self.c3.bias.copy_(lin.bias)


def windowed_head8(dim=384, out_dim=128):
    return keras_init(nn.Sequential(nn.Conv2d(dim, 64, 3, stride=2, padding=1), nn.GELU(),
                                    nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Flatten(),
                                    nn.Linear(64 * 16, out_dim), nn.GELU()))


def sample_map(m, ys, xs):
    """Bilinear read of map m (B, C, h, w) at continuous map coordinates
    (pixel u spans [u, u+1)); ys, xs (B, ...) -> (B, ..., C). Border replicate."""
    B, C, h, w = m.shape
    shp = ys.shape[1:]
    gy = (2 * ys / h - 1).reshape(B, -1, 1)
    gx = (2 * xs / w - 1).reshape(B, -1, 1)
    g = torch.stack([gx, gy], -1)                          # (B, M, 1, 2)
    out = F.grid_sample(m.float(), g.float(), mode="bilinear", padding_mode="border", align_corners=False)
    return out[..., 0].permute(0, 2, 1).reshape(B, *shp, C)


def extract_scaled_xy(x, centers, sizes, out):
    """Like scale_ats.extract_scaled with separate row/column sizes: sizes (B, N, 2)."""
    B, C, H, W = x.shape
    N = centers.shape[1]
    t = (torch.arange(out, device=x.device, dtype=torch.float32) + 0.5) / out - 0.5
    ys = centers[..., 0, None] + sizes[..., 0, None] * t
    xs = centers[..., 1, None] + sizes[..., 1, None] * t
    gy = (2 * ys / H - 1)[:, :, :, None].expand(B, N, out, out)
    gx = (2 * xs / W - 1)[:, :, None, :].expand(B, N, out, out)
    grid = torch.stack([gx, gy], -1).reshape(B, N * out, out, 2)
    p = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return p.reshape(B, C, N, out, out).permute(0, 2, 1, 3, 4)


def feat_coord(y, fy):
    """Continuous coordinate on a padded level map of an original-image coordinate."""
    return (y * fy + PAD) / 4.0


def head_coord(y, fy):
    """Continuous coordinate on the head-output map (window center = feature coord a+8)."""
    return feat_coord(y, fy) - 7.5


def grid_centers(H, W, device):
    ys = torch.arange(H // GRID, device=device, dtype=torch.float32) * GRID + GRID / 2
    xs = torch.arange(W // GRID, device=device, dtype=torch.float32) * GRID + GRID / 2
    return ys, xs


class PyramidATS(nn.Module):
    def __init__(self, n_classes=4, n_patches=16, entropy=1e-4, scale_floor=0.2, head_dim=128,
                 smooth=1e-4, hidden=64, trunk="s1b2", sparse_patch=None, trunk_weights=None):
        super().__init__()
        self.trunk_kind = trunk
        deep = trunk == "s2b2"
        yolo = trunk.startswith("yolov8s")      # yolov8s / yolov8s_frozen: YOLOv8s layers 0-4 (mc_yolo.py)
        self.stride, self.feat, self.win = (8, 384, 8) if deep or yolo else (4, FEAT, 16)
        self.sp = sparse_patch or (192 if deep or yolo else SP)         # sparse patch side (resized px)
        self.linear_transform = ImageLinearTransform()
        if yolo:
            from mc_yolo import YoloTrunk, COCO
            self.feature = YoloTrunk(weights=trunk_weights or COCO, frozen=trunk.endswith("_frozen"))
            self.feat = self.feature.out_channels
        else:
            self.feature = SmallDinoFeatures(n_blocks=2, out_dim=head_dim, stage2_blocks=2 if deep else 0)
        self._init_head = self.feature.head                               # windowed head, for weight transfer
        del self.feature.head
        if deep or yolo:
            self.head = AtrousHead8(self.feat, head_dim)
        else:
            self.head = AtrousHead(FEAT, head_dim)
            self.head.load_from_spatial(self._init_head)
        del self._init_head
        self.l2 = L2Normalize()
        self.classifier = keras_init(nn.Linear(head_dim, n_classes))
        C = self.feat * len(DENSE)
        self.pos_head = nn.Sequential(
            nn.Conv2d(C, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, 1, 1))
        self.scale_mlp = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, hidden), nn.GELU(),
                                       nn.Linear(hidden, len(LEVELS)))
        self.n_patches, self.entropy, self.scale_floor, self.smooth = n_patches, entropy, scale_floor, smooth
        self.register_buffer("scales", torch.tensor(SCALES), persistent=False)

    # ------------------------------------------------------------ pieces
    def fc(self, y, fy):
        """Continuous coordinate on a padded level map of an original-image coordinate."""
        return (y * fy + PAD) / self.stride

    def hc(self, y, fy):
        """Continuous coordinate on the head-output map (window a covers feature px a..a+win-1)."""
        return self.fc(y, fy) - self.win / 2 + 0.5

    def level_maps(self, x, levels):
        """Frozen trunk maps of whole images resized by f and zero padded.
        Returns {k: (map bf16 (B, 192, h, w), (fy, fx))}."""
        B, _, H, W = x.shape
        out = {}
        for k in levels:
            f = LEVELS[k]
            h, w = int(round(H * f)), int(round(W * f))
            xi = x if (h, w) == (H, W) else F.interpolate(x, size=(h, w), mode="bilinear",
                                                         align_corners=False, antialias=f < 1)
            xi = F.pad(xi, (PAD, PAD, PAD, PAD))
            out[k] = (self.feature.pooled(xi), (h / H, w / W))
        return out

    def fused_grid(self, maps, H, W):
        """(B, 576, Hg, Wg) dense-level features at the grid centers."""
        dev = next(iter(maps.values()))[0].device
        ys, xs = grid_centers(H, W, dev)
        B = next(iter(maps.values()))[0].shape[0]
        Y = ys.view(1, -1, 1).expand(B, -1, len(xs)); X = xs.view(1, 1, -1).expand(B, len(ys), -1)
        parts = []
        for k in DENSE:
            m, (fy, fx) = maps[k]
            parts.append(sample_map(m, self.fc(Y, fy), self.fc(X, fx)).permute(0, 3, 1, 2))
        return torch.cat(parts, 1)

    def position(self, fused):
        B, _, h, w = fused.shape
        logits = self.pos_head(fused).reshape(B, -1)
        p = torch.softmax(logits, -1)
        if 0 < self.smooth < 1:
            p = p * (1 - self.smooth) + self.smooth / p.shape[1]
        return p.reshape(B, h, w)

    def log_q_grid(self, fused):
        ctx = F.avg_pool2d(fused, 3, stride=1, padding=1, count_include_pad=False)
        return torch.log_softmax(self.scale_mlp(ctx.permute(0, 2, 3, 1)), -1)    # (B, h, w, S)

    def floored(self, log_q):
        q = log_q.exp()
        return (1 - self.scale_floor) * q + self.scale_floor / q.shape[-1] if self.scale_floor > 0 else q

    def head_at(self, hmap, fy, fx, ys, xs):
        """Head output (unnormalized) at original coordinates ys, xs (B, ...)."""
        return sample_map(hmap, self.hc(ys, fy), self.hc(xs, fx))

    def sparse_head(self, x, centers, k):
        """Head output at centers (M, 3: batch, y, x) for a sparse level k via local patches.

        The 112 px patch is aligned to the pixel grid of the (virtual) dense
        level map, and its head map is read at the same fractional coordinate as
        the dense path would, so the two agree up to trunk context at the patch
        border."""
        f = LEVELS[k]
        Hx, Wx = x.shape[-2:]
        fy, fx = round(Hx * f) / Hx, round(Wx * f) / Wx
        SP = self.sp
        nf = SP // self.stride                                            # feature px per patch
        outs = []
        for b in centers[:, 0].unique().tolist():
            sel = centers[:, 0] == b
            b = int(b)
            yy, xx = centers[sel][:, 1], centers[sel][:, 2]
            u0y = torch.floor(self.fc(yy, fy)) - nf // 2
            u0x = torch.floor(self.fc(xx, fx)) - nf // 2
            st = self.stride
            sy, sx = (st * u0y - PAD) / fy, (st * u0x - PAD) / fx          # patch start, original coords
            ctr = torch.stack([sy + SP / 2 / fy, sx + SP / 2 / fx], -1)[None]
            sizes = torch.stack([torch.full_like(sy, SP / fy), torch.full_like(sx, SP / fx)], -1)[None]
            p = extract_scaled_xy(x[b:b + 1], ctr, sizes, out=SP).reshape(-1, 3, SP, SP)
            hm = self.head(self.feature.pooled(p))
            ey = (self.hc(yy, fy) - u0y)[:, None]; ex = (self.hc(xx, fx) - u0x)[:, None]
            outs.append((sel, sample_map(hm, ey, ex)[:, 0]))
        D = outs[0][1].shape[1]
        res = torch.zeros(centers.shape[0], D, device=x.device)
        for sel, v in outs:
            res[sel] = v
        return res

    def classify_feats(self, v):
        return torch.softmax(self.classifier(self.l2(v)), -1)

    # ------------------------------------------------------------ forwards
    def forward(self, x, n_patches=None, sign=None):
        """Monte Carlo forward. x (B, 3, H, W) in [0, 1]. Returns log P(y|x), p (B, h, w),
        samples (B, N, 3) = (k, i, j), reg. `sign` (list of (cy, cx) or None) adds
        per-level class probabilities at the sign center (for the canonical loss)."""
        N = n_patches or self.n_patches
        x = self.linear_transform(x)
        B, _, H, W = x.shape
        maps = self.level_maps(x, DENSE)
        fused = self.fused_grid(maps, H, W)
        p = self.position(fused)
        lq_grid = self.log_q_grid(fused)
        ij, sp = sample(N, p, replace=True)                                # (B, N, 2), (B, N)
        ys, xs = grid_centers(H, W, x.device)
        cy, cx = ys[ij[..., 0]], xs[ij[..., 1]]                           # (B, N)
        bi = torch.arange(B, device=x.device).view(B, 1).expand(B, N)
        lq = lq_grid[bi, ij[..., 0], ij[..., 1]]                          # (B, N, S)
        qf = self.floored(lq)
        k = torch.multinomial(qf.detach().reshape(B * N, -1), 1).reshape(B, N)
        sa = sp * qf.gather(2, k[..., None])[..., 0]
        self._mc_lq = lq.gather(2, k[..., None])[..., 0]
        feats = torch.zeros(B, N, self.head.c3.out_channels, device=x.device)
        hmaps = {}
        for kk in DENSE:
            m, (fy, fx) = maps[kk]
            hmaps[kk] = (self.head(m), fy, fx)
            sel = k == kk
            if sel.any():
                v = self.head_at(hmaps[kk][0], fy, fx, cy, cx)                # (B, N, D)
                feats = torch.where(sel[..., None], v, feats)
        for kk in SPARSE:
            sel = k == kk
            if sel.any():
                b_, n_ = sel.nonzero(as_tuple=True)
                cen = torch.stack([b_.float(), cy[b_, n_], cx[b_, n_]], -1)
                v = self.sparse_head(x, cen, kk)
                feats = feats.index_put((b_, n_), v)
        probs = self.classify_feats(feats)                                  # (B, N, C)
        P = expected(sa, probs, replace=True)
        self._mc = ((torch.stack([k, ij[..., 0], ij[..., 1]], -1)), sa, probs)
        if sign is not None:
            self._sign_probs = self.probs_at_points(x, maps, hmaps, sign)
        reg = multinomial_entropy(p, self.entropy) if self.entropy else p.new_zeros(())
        return torch.log(P.clamp_min(1e-7)), p, self._mc[0], reg

    def probs_at_points(self, x, maps, hmaps, pts):
        """Class probabilities at given points for all 5 levels: {b: (S, C)} for images with a point."""
        out = {}
        for b, c in enumerate(pts):
            if c is None:
                continue
            Y = torch.tensor([[c[0]]], device=x.device, dtype=torch.float32)
            Xc = torch.tensor([[c[1]]], device=x.device, dtype=torch.float32)
            v = []
            for kk in range(len(LEVELS)):
                if kk in DENSE:
                    hm, fy, fx = hmaps[kk]
                    v.append(self.head_at(hm[b:b + 1], fy, fx, Y, Xc)[0, 0])
                else:
                    cen = torch.tensor([[float(b), c[0], c[1]]], device=x.device)
                    v.append(self.sparse_head(x, cen, kk)[0])
            out[b] = self.classify_feats(torch.stack(v))
        return out

    def forward_full(self, x):
        """Exact expectation over all (k, i, j); sparse levels are computed densely
        (affordable for 640x480 crops). Returns log P, att (B, S, h, w), reg."""
        x = self.linear_transform(x)
        B, _, H, W = x.shape
        maps = self.level_maps(x, range(len(LEVELS)))
        fused = self.fused_grid(maps, H, W)
        p = self.position(fused)                                           # (B, h, w)
        lq = self.log_q_grid(fused)                                        # (B, h, w, S)
        self.last_log_q = lq.permute(0, 3, 1, 2)                           # (B, S, h, w)
        att = p[:, None] * self.floored(lq).permute(0, 3, 1, 2)
        ys, xs = grid_centers(H, W, x.device)
        Y = ys.view(1, -1, 1).expand(B, -1, len(xs)); X = xs.view(1, 1, -1).expand(B, len(ys), -1)
        feats = []
        for kk in range(len(LEVELS)):
            m, (fy, fx) = maps[kk]
            feats.append(self.head_at(self.head(m), fy, fx, Y, X))         # (B, h, w, D)
        probs = self.classify_feats(torch.stack(feats, 1))                  # (B, S, h, w, C)
        S, h, w = att.shape[1:]
        self._full_probs = probs.reshape(B, S * h * w, -1)
        P = (att.reshape(B, -1, 1) * self._full_probs).sum(1)
        reg = multinomial_entropy(p, self.entropy) if self.entropy else p.new_zeros(())
        return torch.log(P.clamp_min(1e-7)), att, reg

    @torch.no_grad()
    def attention_maps(self, x):
        """p (B, h, w) and raw log q (B, h, w, S) without patch evaluation (eval helper)."""
        x = self.linear_transform(x)
        B, _, H, W = x.shape
        maps = self.level_maps(x, DENSE)
        fused = self.fused_grid(maps, H, W)
        return self.position(fused), self.log_q_grid(fused)


# ----------------------------------------------------------------- losses
def em_loss(model, y, full, att=None):
    """EM M-step for q: -sum r(k, ij) log q(k | ij) with r under the floored prior (fixed)."""
    if full:
        B = y.shape[0]
        S, h, w = att.shape[1:]
        py = model._full_probs.detach().gather(2, y.view(B, 1, 1).expand(B, S * h * w, 1))[..., 0]
        r = att.detach().reshape(B, -1) * py
        r = r / r.sum(1, keepdim=True).clamp_min(1e-12)
        return -(r * model.last_log_q.reshape(B, -1)).sum(1)
    samples, sa, probs = model._mc
    B = probs.shape[0]
    py = probs.detach().gather(2, y.view(B, 1, 1).expand(B, samples.shape[1], 1))[..., 0]
    r = py / py.sum(1, keepdim=True).clamp_min(1e-12)
    return -(r * model._mc_lq).sum(1)


def em_mean(v, y, signal_only):
    """Scale is defined only where a sign is present: on EMPTY images the likelihood
    is flat in scale and the floored EM target only pulls q toward uniform."""
    if not signal_only:
        return v.mean()
    m = (y > 0).float()
    return (v * m).sum() / m.sum().clamp_min(1.0)


def canonical_terms(lp_levels, z, label, neg_oct=1.0, max_pos_oct=0.75):
    """lp_levels (S, ..., C) log probs at the sign; returns per-term NLL list."""
    rho = torch.log2(torch.tensor(SCALES, device=lp_levels.device)) - math.log2(z / Z_REF)
    terms = []
    k = int(rho.abs().argmin())
    if abs(float(rho[k])) <= max_pos_oct:
        terms.append(-lp_levels[k, ..., label].reshape(-1))
    neg = (rho.abs() >= neg_oct).nonzero().flatten()
    if len(neg):
        terms.append(-lp_levels[neg, ..., 0].reshape(-1))
    return terms


def canonical_loss_full(model, att, geoms, H, W, pos_tol=0.75):
    """Exact path: cells within pos_tol cell steps of the sign center."""
    B, S, h, w = att.shape
    probs = model._full_probs.reshape(B, S, h, w, -1)
    ys, xs = grid_centers(H, W, att.device)
    terms = []
    for b, g in enumerate(geoms):
        if g is None:
            continue
        (cy, cx), z, label = g
        ny = (ys - cy).abs() <= pos_tol * GRID; nx = (xs - cx).abs() <= pos_tol * GRID
        if not (ny.any() and nx.any()):
            continue
        lp = torch.log(probs[b][:, ny][:, :, nx].clamp_min(1e-7))           # (S, a, b, C)
        terms += canonical_terms(lp, z, label)
    return torch.cat(terms).mean() if terms else att.new_zeros(())


def canonical_loss_mc(model, geoms):
    terms = []
    for b, pr in model._sign_probs.items():
        (_, _), z, label = geoms[b]
        terms += canonical_terms(torch.log(pr.clamp_min(1e-7)), z, label)
    return torch.cat(terms).mean() if terms else torch.zeros((), device=next(model.parameters()).device)


# ----------------------------------------------------------------- data
class AugFull:
    """Full images with random crop-and-resize: zoom r ~ log-U[1, r_max]; the
    window of side 1/r of the image contains the sign (signal images) and is
    resized back to H x W. Deterministic in (seed, item, epoch); eval = identity."""

    def __init__(self, root, items, H=960, W=1280, train=True, seed=0, r_max=1.6):
        self._root, self._items, self._H, self._W = root, items, H, W
        self._train, self._seed, self._epoch, self._rmax = train, seed, 0, r_max
        # sign center from the dataset item when present (multi-class datasets), else the 3-class lookup
        self.centers = [tuple(it["center"]) if it.get("center") else
                        (sign_center(it["key"], it["label"], H, W) if it["label"] > 0 else None) for it in items]

    def __len__(self):
        return len(self._items)

    def set_epoch(self, e):
        self._epoch = e

    def params(self, i):
        if not self._train:
            return 1.0, 0.0, 0.0
        rng = np.random.RandomState((self._seed * 1_000_003 + i * 7919 + self._epoch * 104729) % (2 ** 31))
        r = float(np.exp(rng.uniform(0, np.log(self._rmax))))
        wh, ww = self._H / r, self._W / r
        c = self.centers[i]
        if c is None:
            y0 = rng.uniform(0, self._H - wh); x0 = rng.uniform(0, self._W - ww)
        else:
            half = self._items[i]["sign_px"] / 2 + 2
            ylo, yhi = max(0.0, c[0] + half - wh), min(self._H - wh, c[0] - half)
            xlo, xhi = max(0.0, c[1] + half - ww), min(self._W - ww, c[1] - half)
            y0 = rng.uniform(ylo, max(ylo, yhi)); x0 = rng.uniform(xlo, max(xlo, xhi))
            y0 = float(np.clip(y0, 0, self._H - wh)); x0 = float(np.clip(x0, 0, self._W - ww))
        return r, y0, x0

    def crop_center(self, i):
        c = self.centers[i]
        if c is None:
            return None
        r, y0, x0 = self.params(i)
        return ((c[0] - y0) * r, (c[1] - x0) * r)

    def sign_size(self, i):
        return self._items[i]["sign_px"] * self.params(i)[0]

    def __getitem__(self, i):
        r, y0, x0 = self.params(i)
        with Image.open(os.path.join(self._root, self._items[i]["key"] + ".jpg")) as im:
            im = im.convert("RGB")
            if r != 1.0:
                im = im.crop((x0, y0, x0 + self._W / r, y0 + self._H / r)).resize((self._W, self._H), Image.BILINEAR)
            return np.asarray(im, dtype=np.uint8), self._items[i]["label"]


def geometry(ds, idx):
    out = []
    for i in idx.tolist():
        c = ds.crop_center(i)
        out.append(None if c is None else (c, ds.sign_size(i), ds._items[i]["label"]))
    return out


TASK_OF = {"mtsd_allsl.json": "allsl", "mtsd_speedlimits.json": "3class"}


def load_splits(dataset_json, splits=None, labels=None, data_root=None):
    """Train / held-out / test item lists from the files written by select_images.py (stage 4).

    splits: directory with train.csv, heldout.csv, test.csv (column `key`, in iteration order);
            default splits/<task>_seed0, task = TASK_OF[basename(dataset_json)].
    labels: key,label CSV (class names), independent of the split; default labels/<task>.csv, with the class
            list in labels/<task>_classes.csv (index,name).
    Returns the dataset_json item dicts (train / held-out from its 'train' list, test from 'val') in the order
    of the CSVs. Labels and the class list are checked against dataset_json; with `data_root`, every image file
    <data_root>/<train|val>/<key>.jpg must exist."""
    import csv
    task = TASK_OF.get(os.path.basename(dataset_json))
    splits = splits or os.path.join("splits", f"{task}_seed0")
    labels = labels or os.path.join("labels", f"{task}.csv")
    rd = lambda f: list(csv.DictReader(open(f, newline="")))
    D = json.load(open(dataset_json)); classes = D["meta"]["classes"]
    cfile = labels[:-4] + "_classes.csv"
    if os.path.exists(cfile) and [r["name"] for r in sorted(rd(cfile), key=lambda r: int(r["index"]))] != classes:
        raise ValueError(f"{cfile} does not match the classes of {dataset_json}")
    label = {r["key"]: r["label"] for r in rd(labels)}
    out = []
    for name, src in (("train", "train"), ("heldout", "train"), ("test", "val")):
        by = {it["key"]: it for it in D[src]}; items = []
        for r in rd(os.path.join(splits, name + ".csv")):
            k = r["key"]
            if k not in by:
                raise KeyError(f"{splits}/{name}.csv: {k} is not in {dataset_json}['{src}']")
            if label.get(k) != classes[by[k]["label"]]:
                raise ValueError(f"{labels}: {k} is {label.get(k)}, {dataset_json} says {classes[by[k]['label']]}")
            items.append(by[k])
        if data_root is not None:
            miss = [it["key"] for it in items if not os.path.exists(os.path.join(data_root, src, it["key"] + ".jpg"))]
            if miss:
                raise FileNotFoundError(f"{len(miss)} {name} images missing under {data_root}/{src}, e.g. {miss[0]}.jpg")
        out.append(items)
    return tuple(out)


def heldout_split(items, frac=0.1, seed=0):
    rng = np.random.RandomState(seed)
    tr, ho = [], []
    for c in sorted({i["label"] for i in items}):
        it = sorted([i for i in items if i["label"] == c], key=lambda i: i["key"])
        idx = rng.permutation(len(it)); n = int(round(frac * len(it)))
        ho += [it[j] for j in idx[:n]]; tr += [it[j] for j in idx[n:]]
    return tr, ho


# ----------------------------------------------------------------- evaluation
@torch.no_grad()
def classify(model, xs, ys, dev, full=False, draws=1, batch=4):
    model.eval()
    errs, losses = [], []
    for d in range(draws):
        torch.manual_seed(1000 + d)
        lps = []
        for i in range(0, len(xs), batch):
            x = torch.from_numpy(np.stack(xs[i:i + batch])).permute(0, 3, 1, 2).to(dev).float() / 255.
            lps.append(model.forward_full(x)[0] if full else model(x)[0])
        lp = torch.cat(lps); y = torch.tensor(ys, device=dev)
        errs.append((lp.argmax(1) != y).float().mean().item())
        losses.append(F.nll_loss(lp, y).item())
    model.train()
    return float(np.mean(errs)), float(np.mean(losses)), errs


@torch.no_grad()
def diagnose(model, xs, cs, zs, dev, n_samples=16):
    """Position and scale statistics on signal images (eval mode)."""
    model.eval()
    ls = np.log2(SCALES)
    rec = {"mass_in_box": [], "entropy": [], "cells": [], "samples_in_box": [], "Eq_logs": []}
    for x, c, z in zip(xs, cs, zs):
        xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        H, W = xt.shape[-2:]
        p, lq = model.attention_maps(xt)
        p, q = p[0], lq[0].exp()
        ys, xs_ = grid_centers(H, W, dev)
        rad = max(z / 2, GRID / 2)
        box = ((ys - c[0]).abs() <= rad)[:, None] & ((xs_ - c[1]).abs() <= rad)[None, :]
        pb = p * box
        rec["mass_in_box"].append(float(pb.sum()))
        rec["entropy"].append(float(-(p * torch.log(p + 1e-12)).sum()))
        w_ = pb / pb.sum().clamp_min(1e-12)
        rec["Eq_logs"].append(float((w_[..., None] * q).sum((0, 1)).cpu().numpy() @ ls))
        idx = torch.multinomial(p.reshape(-1), n_samples, replacement=True)
        ii, jj = idx // p.shape[1], idx % p.shape[1]
        rec["cells"].append(len(set(idx.tolist())))
        rec["samples_in_box"].append(float(box[ii, jj].float().mean()))
    model.train()
    zs = np.array(zs); E = np.array(rec["Eq_logs"])
    ideal = np.log2(np.clip(zs / Z_REF, SCALES[0], SCALES[-1]))
    out = {k: float(np.mean(v)) for k, v in rec.items() if k != "Eq_logs"}
    out["corr_logsize_logscale"] = float(np.corrcoef(np.log2(zs), E)[0, 1])
    out["mean_abs_log2_err"] = float(np.abs(E - ideal).mean())
    out["bands"] = {f"{lo}-{hi}": float(2 ** E[(zs >= lo) & (zs < hi)].mean())
                    for lo, hi in [(0, 28), (28, 40), (40, 55), (55, 1000)] if ((zs >= lo) & (zs < hi)).any()}
    out["frac_single_cell"] = float(np.mean(np.array(rec["cells"]) == 1))
    return out


def fmt(d):
    return (f"box mass {d['mass_in_box']:.2f} H(p) {d['entropy']:.2f} cells {d['cells']:.2f} "
            f"in-box {d['samples_in_box']:.2f} | scale corr {d['corr_logsize_logscale']:.2f} "
            f"|err| {d['mean_abs_log2_err']:.3f} bands " + " ".join(f"{k}:{v:.2f}" for k, v in d["bands"].items()))


def crop_signals(ds):
    xs, cs, zs = [], [], []
    for i in range(len(ds)):
        c = ds.crop_center(i)
        if c is None:
            continue
        xs.append(ds[i][0]); cs.append(c); zs.append(ds.sign_size(i))
    return xs, cs, zs


# ----------------------------------------------------------------- commands
def save_ckpt(model, path):
    """Trainable state only: the frozen DINOv3 trunk is left out unless it is being fine-tuned
    (feature.set_finetune(True)); load_ckpt then restores the fine-tuned trunk as well."""
    ft = getattr(model.feature, "finetune", False)
    torch.save({k: v for k, v in model.state_dict().items() if ft or not k.startswith("feature.trunk")}, path)


def load_ckpt(model, path, dev):
    sd = torch.load(path, map_location=dev)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("feature.trunk")]
    assert not bad and not unexpected, (bad, unexpected)


def cmd_jumpstart(args, dev):
    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    tr_items, ho_items = select(full, (0, 100)), select(full, (100, 130), per_class_bg_offset=100)
    train = ZoomCrops(root, tr_items, full.high_shape, train=True, seed=args.seed)
    held = ZoomCrops(root, ho_items, full.high_shape, train=False, seed=12345)
    ho_x = [held[i][0] for i in range(len(held))]; ho_y = [held[i][1] for i in range(len(held))]
    ho_sig = crop_signals(held)
    model = PyramidATS(4, n_patches=args.n_patches, entropy=args.regularizer_strength,
                       scale_floor=args.scale_floor).to(dev)
    if args.init_head:
        sd = torch.load(args.init_head, map_location=dev)
        tmp = SmallDinoFeatures(n_blocks=2).to(dev).head
        tmp.load_state_dict({k[len("feature.head."):]: v for k, v in sd.items() if k.startswith("feature.head.")})
        model.head.load_from_spatial(tmp)
        model.classifier.load_state_dict({k[len("classifier."):]: v for k, v in sd.items() if k.startswith("classifier.")})
        print(f"head and classifier initialized from {args.init_head}", flush=True)
    if args.init:
        load_ckpt(model, args.init, dev); print(f"initialized from {args.init}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable parameters:", sum(p.numel() for p in params), flush=True)
    opt = torch.optim.Adam(params, lr=args.lr)
    loader = ThreadedLoader(IndexedCrops(train), args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
    labels = torch.tensor([it["label"] for it in train._items], device=dev)
    out = os.path.join(args.output, f"seed{args.seed}"); os.makedirs(out, exist_ok=True)
    history = []
    for epoch in range(args.epochs):
        train.set_epoch(epoch); t0 = time.time(); tot = cor = n = 0.0; parts = np.zeros(3); nb = 0
        for x, idx in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0; y = labels[idx.to(dev)]
            lp, att, reg = model.forward_full(x)
            nll = F.nll_loss(lp, y)
            em = em_mean(em_loss(model, y, True, att), y, args.em_signal_only) if args.scale_em > 0 else lp.new_zeros(())
            geo = geometry(train, idx)
            can = canonical_loss_full(model, att, geo, *x.shape[-2:]) if args.canonical > 0 else lp.new_zeros(())
            loss = nll + reg + args.scale_em * em + args.canonical * can
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            tot += nll.item() * len(y); cor += (lp.argmax(1) == y).sum().item(); n += len(y)
            parts += [em.item(), can.item(), 0]; nb += 1
        rec = {"epoch": epoch, "train_loss": tot / n, "train_error": 1 - cor / n, "em": parts[0] / nb,
               "canonical": parts[1] / nb, "seconds": time.time() - t0}
        msg = (f"epoch {epoch:4d}  nll {rec['train_loss']:.4f}  err {rec['train_error']:.3f}  em {rec['em']:.3f}  "
               f"canon {rec['canonical']:.3f}  {rec['seconds']:.1f}s")
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            rec["held_error"], rec["held_loss"], _ = classify(model, ho_x, ho_y, dev, full=True)
            rec["held_diag"] = diagnose(model, *ho_sig, dev)
            msg += f"\n      held err {rec['held_error']:.3f} loss {rec['held_loss']:.3f} | {fmt(rec['held_diag'])}"
            save_ckpt(model, os.path.join(out, f"weights_e{epoch + 1:03d}.pt"))
        history.append(rec); print(msg, flush=True)
        json.dump({"args": vars(args), "history": history}, open(os.path.join(out, "history.json"), "w"), indent=1)
    save_ckpt(model, os.path.join(out, "weights.pt"))
    print("DONE", flush=True)


def cmd_train(args, dev):
    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    tr_items, ho_items, te_items = load_splits(args.dataset_json, args.splits, args.labels, data_root=args.data)
    train = AugFull(root, tr_items, train=True, seed=args.seed, r_max=args.zoom_max)
    held = AugFull(root, ho_items, train=False)
    ho_x = [held[i][0] for i in range(len(held))]; ho_y = [it["label"] for it in ho_items]
    ho_sig = crop_signals(held)
    freq = np.bincount([it["label"] for it in tr_items], minlength=4) / len(tr_items)
    cw = torch.tensor((1.0 / len(freq)) / freq, dtype=torch.float32, device=dev)
    print(f"train {len(tr_items)} held-out {len(ho_items)} (signals {len(ho_sig[0])}); class weights {cw.tolist()}", flush=True)
    model = PyramidATS(4, n_patches=args.n_patches, entropy=args.regularizer_strength,
                       scale_floor=args.scale_floor).to(dev)
    load_ckpt(model, args.init, dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    loader = ThreadedLoader(IndexedCrops(train), args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
    labels = torch.tensor([it["label"] for it in tr_items], device=dev)
    out = args.output; os.makedirs(out, exist_ok=True)
    history, best = [], None
    for epoch in range(args.epochs):
        train.set_epoch(epoch); t0 = time.time(); tot = cor = n = 0.0; ems = cans = 0.0; nb = 0
        for x, idx in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0; y = labels[idx.to(dev)]
            geo = geometry(train, idx)
            lp, p, smp, reg = model(x, sign=[g[0] if g else None for g in geo] if args.canonical > 0 else None)
            nll = (F.nll_loss(lp, y, reduction="none") * cw[y]).mean()
            em = em_mean(em_loss(model, y, False) * cw[y], y, args.em_signal_only) if args.scale_em > 0 else lp.new_zeros(())
            can = canonical_loss_mc(model, geo) if args.canonical > 0 else lp.new_zeros(())
            loss = nll + reg + args.scale_em * em + args.canonical * can
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            tot += nll.item() * len(y); cor += (lp.argmax(1) == y).sum().item(); n += len(y)
            ems += em.item(); cans += can.item(); nb += 1
        rec = {"epoch": epoch, "train_loss": tot / n, "train_error": 1 - cor / n, "em": ems / nb,
               "canonical": cans / nb, "seconds": time.time() - t0}
        msg = (f"epoch {epoch:4d}  loss {rec['train_loss']:.4f}  err {rec['train_error']:.4f}  em {rec['em']:.3f}  "
               f"canon {rec['canonical']:.3f}  {rec['seconds']:.1f}s")
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            rec["held_error"], rec["held_loss"], _ = classify(model, ho_x, ho_y, dev, draws=2)
            rec["held_diag"] = diagnose(model, *ho_sig, dev)
            msg += f"\n      held err {rec['held_error']:.4f} loss {rec['held_loss']:.4f} | {fmt(rec['held_diag'])}"
            path = os.path.join(out, f"weights_e{epoch + 1:03d}.pt"); save_ckpt(model, path)
            key = (rec["held_error"], rec["held_loss"])
            if best is None or key < best[0]:
                best = (key, path, epoch + 1)
        history.append(rec); print(msg, flush=True)
        json.dump({"args": vars(args), "history": history, "best": best}, open(os.path.join(out, "history.json"), "w"), indent=1)
    print(f"best held-out checkpoint: epoch {best[2]} (error {best[0][0]:.4f}, loss {best[0][1]:.4f})", flush=True)
    summary = {"best_epoch": best[2], "best_held": best[0], "final_train_loss": history[-1]["train_loss"],
               "final_train_error": history[-1]["train_error"]}
    if args.evaluate_test:
        load_ckpt(model, best[1], dev)
        troot = os.path.join(args.data, "val")
        xs = [load_rgb(os.path.join(troot, it["key"] + ".jpg")) for it in te_items]
        ys = [it["label"] for it in te_items]
        err, loss, errs = classify(model, xs, ys, dev, draws=5)
        tsig = AugFull(troot, te_items, train=False)
        summary["test"] = {"error_mean_5_draws": err, "errors": errs, "loss": loss,
                           "diag": diagnose(model, *crop_signals(tsig), dev)}
        print(f"TEST (epoch {best[2]}): error {err:.4f} (draws {[round(e, 4) for e in errs]}) loss {loss:.4f}\n"
              f"  {fmt(summary['test']['diag'])}", flush=True)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["jumpstart", "train"])
    ap.add_argument("--data", default="data/mtsd_sl_1280")
    ap.add_argument("--dataset_json", default="mtsd_speedlimits.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--init_head", default=None, help="scale_ats checkpoint whose head/classifier seed the model")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n_patches", type=int, default=16)
    ap.add_argument("--regularizer_strength", type=float, default=1e-4)
    ap.add_argument("--scale_floor", type=float, default=0.2)
    ap.add_argument("--scale_em", type=float, default=1.0)
    ap.add_argument("--canonical", type=float, default=1.0)
    ap.add_argument("--em_signal_only", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--splits", default=None, help="split directory from select_images.py with train/heldout/test.csv (default splits/<task>_seed0)")
    ap.add_argument("--labels", default=None, help="key,label CSV from select_images.py (default labels/<task>.csv)")
    ap.add_argument("--zoom_max", type=float, default=1.6)
    ap.add_argument("--evaluate_test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda"
    {"jumpstart": cmd_jumpstart, "train": cmd_train}[args.command](args, dev)


if __name__ == "__main__":
    main()
