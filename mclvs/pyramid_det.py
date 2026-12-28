#!/usr/bin/env python
"""Speed-limit sign detection with Monte Carlo position and scale proposals.

Builds on pyramid_ats (frozen DINOv3 stem + 2 stage-1 blocks run densely on the
image at f = 1, 0.71, 0.5; 32/45 px windows from aligned 112 px patches; the
dilated 64 px-window head). Each (scale k, cell i, j) is a square anchor of side
64 * SCALES[k] px centered on the 8 px grid.

Proposal (latent) distribution:  (i, j) ~ softmax(o),  k ~ q(k | i, j).
  o: objectness logits from the fused dense features (sigmoid focal loss,
     target = the cell has a positive anchor at some scale);
  q: scale proposal (cross-entropy toward IoU-weighted scale targets at
     positive cells).
Per window: classifier over {background, 30, 40, 50} and a box regressor.
Anchor labels: IoU >= 0.5 -> class of best GT; best anchor of each GT is positive
if IoU >= 0.3; max IoU < 0.3 -> background; anchors containing most of an ignore
box, or 0.3 <= IoU < 0.5, are ignored. Training windows per image: all positives
plus negatives from N MC proposal samples (hard negatives) and random background
anchors. Inference: N MC samples -> classify + regress -> per-class NMS.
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
from torchvision.ops import batched_nms, sigmoid_focal_loss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pyramid_ats import (PyramidATS, AugFull, heldout_split, load_splits, grid_centers, load_ckpt, save_ckpt,
                         LEVELS, DENSE, SPARSE, GRID)
from scale_ats import SCALES, Z_REF, P0, load_rgb, IndexedCrops
from train_mtsd import SpeedLimits, ThreadedLoader, add_dinov3_args, set_dinov3

SIDES = tuple(P0 * s for s in SCALES)          # 32, 45, 64, 90, 128 px


# ----------------------------------------------------------------- boxes
def make_anchors(H, W, dev):
    """(S, h, w, 4) anchors y0, x0, y1, x1 in original px, flattened order (S, h, w)."""
    ys, xs = grid_centers(H, W, dev)
    S = len(SIDES)
    cy = ys.view(1, -1, 1).expand(S, -1, len(xs)); cx = xs.view(1, 1, -1).expand(S, len(ys), -1)
    half = torch.tensor(SIDES, device=dev).view(S, 1, 1) / 2
    return torch.stack([cy - half, cx - half, cy + half, cx + half], -1)


def box_area(b):
    return (b[..., 2] - b[..., 0]).clamp_min(0) * (b[..., 3] - b[..., 1]).clamp_min(0)


def box_inter(a, b):
    """a (K, 4), b (n, 4) -> (K, n) intersection areas."""
    y0 = torch.maximum(a[:, None, 0], b[None, :, 0]); x0 = torch.maximum(a[:, None, 1], b[None, :, 1])
    y1 = torch.minimum(a[:, None, 2], b[None, :, 2]); x1 = torch.minimum(a[:, None, 3], b[None, :, 3])
    return (y1 - y0).clamp_min(0) * (x1 - x0).clamp_min(0)


def box_iou(a, b):
    inter = box_inter(a, b)
    return inter / (box_area(a)[:, None] + box_area(b)[None, :] - inter).clamp_min(1e-9)


def assign(anc, gt, ign, pos_iou=0.5, neg_iou=0.3, best_min=0.3, ign_ioa=0.5):
    """anc (K, 4); gt (n, 5) = box + class; ign (m, 4).
    Returns labels (K,) in {-1 ignore, 0 background, 1..3}, matched GT index (K,), max IoU (K,)."""
    K = anc.shape[0]
    labels = torch.zeros(K, dtype=torch.long, device=anc.device)
    match = torch.full((K,), -1, dtype=torch.long, device=anc.device)
    miou = torch.zeros(K, device=anc.device)
    if len(gt):
        iou = box_iou(anc, gt[:, :4])
        miou, match = iou.max(1)
        labels[(miou >= neg_iou) & (miou < pos_iou)] = -1
        pos = miou >= pos_iou
        best = iou.argmax(0)                                              # best anchor per GT
        ok = iou[best, torch.arange(len(gt), device=anc.device)] >= best_min
        pos[best[ok]] = True; match[best[ok]] = torch.arange(len(gt), device=anc.device)[ok]
        labels[pos] = gt[match[pos], 4].long()
    if len(ign):
        ioa = box_inter(anc, ign) / box_area(ign)[None, :].clamp_min(1e-9)
        drop = (ioa.max(1).values >= ign_ioa) & (labels == 0)
        labels[drop] = -1
    return labels, match, miou


def encode(anc, gtb):
    """Regression targets for anchors (M, 4) and matched GT boxes (M, 4)."""
    ah, aw = anc[:, 2] - anc[:, 0], anc[:, 3] - anc[:, 1]
    acy, acx = (anc[:, 0] + anc[:, 2]) / 2, (anc[:, 1] + anc[:, 3]) / 2
    gh, gw = gtb[:, 2] - gtb[:, 0], gtb[:, 3] - gtb[:, 1]
    gcy, gcx = (gtb[:, 0] + gtb[:, 2]) / 2, (gtb[:, 1] + gtb[:, 3]) / 2
    return torch.stack([(gcy - acy) / ah, (gcx - acx) / aw, torch.log(gh / ah), torch.log(gw / aw)], -1)


def decode(anc, d):
    ah, aw = anc[:, 2] - anc[:, 0], anc[:, 3] - anc[:, 1]
    acy, acx = (anc[:, 0] + anc[:, 2]) / 2, (anc[:, 1] + anc[:, 3]) / 2
    cy, cx = acy + d[:, 0] * ah, acx + d[:, 1] * aw
    h, w = ah * torch.exp(d[:, 2].clamp(-2, 2)), aw * torch.exp(d[:, 3].clamp(-2, 2))
    return torch.stack([cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2], -1)


# ----------------------------------------------------------------- data
class AugDet(AugFull):
    """AugFull + transformed GT / ignore boxes. A GT box less than half visible after
    the crop becomes an ignore box."""

    def __init__(self, root, items, targets, **kw):
        super().__init__(root, items, **kw)
        self._targets = targets

    def boxes(self, i):
        r, y0, x0 = self.params(i)
        t = self._targets[self._items[i]["key"]]
        H, W = self._H, self._W
        gt, ign = [], []
        for b in t["gt"]:
            nb = [(b[0] - y0) * r, (b[1] - x0) * r, (b[2] - y0) * r, (b[3] - x0) * r]
            cb = [max(0, nb[0]), max(0, nb[1]), min(H, nb[2]), min(W, nb[3])]
            vis = box_area(torch.tensor(cb)) / box_area(torch.tensor(nb)).clamp_min(1e-9)
            if vis >= 0.999:
                gt.append(nb + [b[4]])
            elif vis > 0:
                ign.append(cb)
        for b in t["ignore"]:
            nb = [(b[0] - y0) * r, (b[1] - x0) * r, (b[2] - y0) * r, (b[3] - x0) * r]
            cb = [max(0, nb[0]), max(0, nb[1]), min(H, nb[2]), min(W, nb[3])]
            if cb[2] > cb[0] and cb[3] > cb[1]:
                ign.append(cb)
        return gt, ign


def batch_targets(ds, idx, dev):
    out = []
    for i in idx.tolist():
        g, ig = ds.boxes(i)
        out.append((torch.tensor(g, device=dev, dtype=torch.float32).reshape(-1, 5),
                    torch.tensor(ig, device=dev, dtype=torch.float32).reshape(-1, 4)))
    return out


# ----------------------------------------------------------------- model
class PyramidDet(PyramidATS):
    def __init__(self, n_classes=4, n_patches=16, scale_floor=0.05, **kw):
        super().__init__(n_classes, n_patches=n_patches, entropy=0.0, scale_floor=scale_floor, smooth=0.0, **kw)
        self.regressor = nn.Linear(self.head.c3.out_channels, 4)
        nn.init.zeros_(self.regressor.weight); nn.init.zeros_(self.regressor.bias)
        with torch.no_grad():
            self.pos_head[-1].bias.fill_(-math.log(99.0))                # objectness prior 0.01

    def proposals(self, x):
        """Shared dense part: maps, objectness logits (B, h, w), log q (B, h, w, S), dense head maps."""
        B, _, H, W = x.shape
        maps = self.level_maps(x, DENSE)
        fused = self.fused_grid(maps, H, W)
        o = self.pos_head(fused)[:, 0]
        lq = self.log_q_grid(fused)
        hmaps = {k: (self.head(maps[k][0]), *maps[k][1]) for k in DENSE}
        return o, lq, hmaps

    def draw(self, o, lq, N, floor=None, T=1.0):
        """MC proposals: (i, j) ~ softmax(o / T), k ~ floored q. Returns (B, N, 3) = (k, i, j)."""
        B, h, w = o.shape
        p = torch.softmax(o.reshape(B, -1) / T, -1)
        cell = torch.multinomial(p, N, replacement=True)
        i, j = cell // w, cell % w
        q = lq.exp()[torch.arange(B, device=o.device)[:, None], i, j]            # (B, N, S)
        e = self.scale_floor if floor is None else floor
        q = (1 - e) * q + e / q.shape[-1]
        k = torch.multinomial(q.reshape(B * N, -1), 1).reshape(B, N)
        return torch.stack([k, i, j], -1)

    def window_feats(self, x, hmaps, kij, H, W):
        """Head features (M, D) for windows kij (M, 4) = (batch, k, i, j)."""
        ys, xs = grid_centers(H, W, x.device)
        cy, cx = ys[kij[:, 2]], xs[kij[:, 3]]
        feats = torch.zeros(len(kij), self.head.c3.out_channels, device=x.device)
        for kk in range(len(LEVELS)):
            sel = (kij[:, 1] == kk).nonzero().flatten()
            if not len(sel):
                continue
            if kk in hmaps:
                hm, fy, fx = hmaps[kk]
                for b in kij[sel, 0].unique().tolist():
                    s2 = sel[kij[sel, 0] == b]
                    v = self.head_at(hm[b:b + 1], fy, fx, cy[s2][None], cx[s2][None])[0]
                    feats = feats.index_put((s2,), v)
            else:
                cen = torch.stack([kij[sel, 0].float(), cy[sel], cx[sel]], -1)
                feats = feats.index_put((sel,), self.sparse_head(x, cen, kk))
        return feats

    def heads(self, feats):
        return self.classifier(self.l2(feats)), self.regressor(feats)

    @torch.no_grad()
    def detect(self, x, N=16, exhaustive=False, score_min=0.01, nms_iou=0.5, max_det=100, T=1.0):
        """Returns per image: boxes (M, 4), scores (M,), classes (M,), sampled anchors (n, 4)."""
        x = self.linear_transform(x)
        B, _, H, W = x.shape
        o, lq, hmaps = self.proposals(x)
        if exhaustive:                                                     # reference: sparse levels densely
            for k, (m, (fy, fx)) in self.level_maps(x, SPARSE).items():
                hmaps[k] = (self.head(m), fy, fx)
        S, h, w = len(SIDES), o.shape[1], o.shape[2]
        anc = make_anchors(H, W, x.device).reshape(-1, 4)
        out = []
        for b in range(B):
            if exhaustive:
                kij = torch.stack(torch.meshgrid(torch.arange(S, device=x.device), torch.arange(h, device=x.device),
                                                 torch.arange(w, device=x.device), indexing="ij"), -1).reshape(-1, 3)
            else:
                kij = torch.unique(self.draw(o[b:b + 1], lq[b:b + 1], N, floor=0.0, T=T)[0], dim=0)
            feats = []
            for c0 in range(0, len(kij), 8192):
                kk = kij[c0:c0 + 8192]
                feats.append(self.window_feats(x[b:b + 1], {k: (v[0][b:b + 1], v[1], v[2]) for k, v in hmaps.items()},
                                               torch.cat([torch.zeros_like(kk[:, :1]), kk], 1), H, W))
            feats = torch.cat(feats)
            logit, reg = self.heads(feats)
            prob = torch.softmax(logit, -1)
            flat = kij[:, 0] * h * w + kij[:, 1] * w + kij[:, 2]
            a = anc[flat]
            boxes = decode(a, reg)
            sc, cl = prob[:, 1:].max(1); cl = cl + 1
            keep = sc >= score_min
            boxes, sc, cl = boxes[keep], sc[keep], cl[keep]
            k2 = batched_nms(boxes[:, [1, 0, 3, 2]], sc, cl, nms_iou)[:max_det]
            out.append({"boxes": boxes[k2], "scores": sc[k2], "classes": cl[k2], "anchors": a,
                        "bg_min": float(prob[:, 0].min()) if len(prob) else 1.0})
        return out


# ----------------------------------------------------------------- loss
def det_loss(model, x, targets, N=16, n_rand=16, max_pos=64, w_obj=1.0, w_q=1.0, w_cls=1.0, w_reg=1.0):
    x = model.linear_transform(x)
    B, _, H, W = x.shape
    o, lq, hmaps = model.proposals(x)
    S, h, w = len(SIDES), o.shape[1], o.shape[2]
    anc = make_anchors(H, W, x.device).reshape(-1, 4)
    with torch.no_grad():
        mc = model.draw(o.detach(), lq.detach(), N)                       # (B, N, 3)
    obj_t = torch.zeros(B, h, w, device=x.device); obj_m = torch.ones(B, h, w, device=x.device)
    q_terms, sel_all, lab_all, reg_t, reg_idx = [], [], [], [], []
    stats = {"pos": 0, "neg": 0, "mc_pos": 0}
    for b, (gt, ign) in enumerate(targets):
        labels, match, miou = assign(anc, gt, ign)
        L = labels.view(S, h, w)
        posc = (L > 0).any(0); ignc = (L < 0).any(0) & ~posc
        obj_t[b] = posc.float(); obj_m[b] = (~ignc).float()
        if posc.any():                                                    # scale targets at positive cells
            wts = (miou.view(S, h, w) * (L > 0)).permute(1, 2, 0)[posc]   # (P, S)
            tq = wts / wts.sum(1, keepdim=True)
            q_terms.append(-(tq * lq[b][posc]).sum(1))
        pos = (labels > 0).nonzero().flatten()
        if len(pos) > max_pos:
            pos = pos[torch.randperm(len(pos), device=x.device)[:max_pos]]
        flat_mc = mc[b, :, 0] * h * w + mc[b, :, 1] * w + mc[b, :, 2]
        mcs = flat_mc[labels[flat_mc] >= 0].unique()
        bg = (labels == 0).nonzero().flatten()
        rnd = bg[torch.randint(0, len(bg), (n_rand,), device=x.device)] if len(bg) else bg
        sel = torch.unique(torch.cat([pos, mcs, rnd]))
        stats["pos"] += len(pos); stats["neg"] += int((labels[sel] == 0).sum()); stats["mc_pos"] += int((labels[mcs] > 0).sum())
        sel_all.append(torch.stack([torch.full_like(sel, b), sel // (h * w), (sel % (h * w)) // w, sel % w], 1))
        lab_all.append(labels[sel])
        isp = labels[sel] > 0
        if isp.any():
            reg_idx.append(len(torch.cat(lab_all)) - len(sel) + isp.nonzero().flatten())
            reg_t.append(encode(anc[sel[isp]], gt[match[sel[isp]], :4]))
    kij = torch.cat(sel_all); lab = torch.cat(lab_all)
    feats = model.window_feats(x, hmaps, kij, H, W)
    logit, reg = model.heads(feats)
    l_cls = F.cross_entropy(logit, lab)
    l_reg = (F.smooth_l1_loss(reg[torch.cat(reg_idx)], torch.cat(reg_t), beta=1 / 9, reduction="sum")
             / max(1, len(torch.cat(reg_idx)))) if reg_idx else logit.new_zeros(())
    npos = obj_t.sum().clamp_min(1.0)
    l_obj = (sigmoid_focal_loss(o, obj_t, alpha=0.25, gamma=2.0, reduction="none") * obj_m).sum() / npos
    l_q = torch.cat(q_terms).mean() if q_terms else logit.new_zeros(())
    loss = w_obj * l_obj + w_q * l_q + w_cls * l_cls + w_reg * l_reg
    stats.update({"obj": l_obj.item(), "q": l_q.item(), "cls": l_cls.item(), "reg": l_reg.item(),
                  "cls_err": float((logit.argmax(1) != lab).float().mean())})
    return loss, stats


# ----------------------------------------------------------------- evaluation
def average_precision(dets, gts, ignores, n_cls=3, iou_thr=0.5):
    """VOC all-point AP per class. dets: per image dict(boxes, scores, classes) (CPU tensors);
    gts: per image (n, 5); ignores: per image (m, 4). Detections matching an ignore box are dropped."""
    aps = {}
    for c in range(1, n_cls + 1):
        recs, npos = [], 0
        for d, g, ig in zip(dets, gts, ignores):
            gc = g[g[:, 4] == c][:, :4]; npos += len(gc)
            m = d["classes"] == c
            bx, sc = d["boxes"][m], d["scores"][m]
            used = torch.zeros(len(gc), dtype=torch.bool)
            for t in sc.argsort(descending=True).tolist():
                if len(gc):
                    iou = box_iou(bx[t:t + 1], gc)[0]
                    j = int(iou.argmax())
                    if iou[j] >= iou_thr and not used[j]:
                        used[j] = True; recs.append((float(sc[t]), 1)); continue
                if len(ig) and float((box_inter(bx[t:t + 1], ig)[0] / box_area(bx[t:t + 1])).max()) >= 0.5:
                    continue
                if len(g) and float(box_iou(bx[t:t + 1], g[:, :4])[0].max()) >= iou_thr:
                    recs.append((float(sc[t]), 0)); continue          # duplicate / wrong class on a GT
                recs.append((float(sc[t]), 0))
        if npos == 0:
            continue
        recs.sort(key=lambda r: -r[0])
        tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([1 - r[1] for r in recs])
        rec = tp / npos if len(recs) else np.zeros(1); prec = tp / np.maximum(tp + fp, 1e-9) if len(recs) else np.zeros(1)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return aps


def evaluate(model, xs, gts, ignores, labels, dev, N=16, exhaustive=False, tau=0.5, seed=0, batch=4, T=1.0, n_cls=3):
    """mAP@0.5, recall of GT by sampled anchors (IoU >= 0.5), image-level error, per-image top scores."""
    model.eval(); torch.manual_seed(seed)
    dets, top = [], []
    with torch.no_grad():
        for i in range(0, len(xs), batch):
            x = torch.from_numpy(np.stack(xs[i:i + batch])).permute(0, 3, 1, 2).to(dev).float() / 255.
            for d in model.detect(x, N=N, exhaustive=exhaustive, T=T):
                d = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()}
                dets.append(d)
    model.train()
    aps = average_precision(dets, gts, ignores, n_cls=n_cls)
    hit = tot = 0
    for d, g in zip(dets, gts):
        if len(g):
            tot += len(g); hit += int((box_iou(g[:, :4], d["anchors"]).max(1).values >= 0.5).sum())
            hit_r = None
    rec_box = 0
    for d, g in zip(dets, gts):
        if len(g) and len(d["boxes"]):
            rec_box += int((box_iou(g[:, :4], d["boxes"]).max(1).values >= 0.5).sum())
    top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dets]
    pred = [c if s > tau else 0 for s, c in top]
    err = float(np.mean([p != l for p, l in zip(pred, labels)]))
    presence = float(np.mean([(p > 0) != (l > 0) for p, l in zip(pred, labels)]))
    sig = [(p, l) for p, l in zip(pred, labels) if l > 0]
    cls_err = float(np.mean([p != l for p, l in sig])) if sig else 0.0
    return {"mAP": float(np.mean(list(aps.values()))) if aps else 0.0, "AP": aps,
            "anchor_recall": hit / max(tot, 1), "box_recall": rec_box / max(tot, 1),
            "image_error": err, "presence_error": presence, "class_error_signal": cls_err, "top": top, "dets": dets}


def best_tau(top, labels):
    cands = sorted({s for s, _ in top} | {0.5})
    best = (2.0, 0.5)
    for t in cands:
        e = np.mean([(c if s > t else 0) != l for (s, c), l in zip(top, labels)])
        if e < best[0]:
            best = (float(e), float(t))
    return best


@torch.no_grad()
def scale_position_stats(model, xs, gts, dev, N=16, T=1.0):
    """At each GT: E_q[log2 s] at the GT-center cell vs log2(size / Z_REF); objectness mass in GT boxes;
    fraction of MC samples inside a GT box; entropy of softmax(o)."""
    model.eval()
    E, ideal, mass, inbox, ent = [], [], [], [], []
    ls = torch.log2(torch.tensor(SCALES, device=dev))
    for x, g in zip(xs, gts):
        if not len(g):
            continue
        xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        H, W = xt.shape[-2:]
        o, lq, _ = model.proposals(xt)
        p = torch.softmax(o.reshape(-1) / T, 0).reshape(o.shape[1:])
        ent.append(float(-(p * torch.log(p + 1e-12)).sum()))
        ys, xs_ = grid_centers(H, W, dev)
        inside = torch.zeros_like(p, dtype=torch.bool)
        for b in g.to(dev):
            cy, cx = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; z = float(torch.sqrt((b[2] - b[0]) * (b[3] - b[1])))
            i, j = int((ys - cy).abs().argmin()), int((xs_ - cx).abs().argmin())
            E.append(float((lq[0, i, j].exp() * ls).sum())); ideal.append(math.log2(z / P0))   # anchor side = sign side
            inside |= ((ys >= b[0]) & (ys <= b[2]))[:, None] & ((xs_ >= b[1]) & (xs_ <= b[3]))[None, :]
        mass.append(float(p[inside].sum()))
        kij = model.draw(o, lq, N, floor=0.0, T=T)[0]
        inbox.append(float(inside[kij[:, 1], kij[:, 2]].float().mean()))
    model.train()
    E, ideal = np.array(E), np.array(ideal)
    sizes = P0 * 2 ** ideal
    bands = {f"{lo}-{hi}": float(2 ** E[(sizes >= lo) & (sizes < hi)].mean())
             for lo, hi in [(0, 28), (28, 40), (40, 55), (55, 1000)] if ((sizes >= lo) & (sizes < hi)).any()}
    return {"scale_corr": float(np.corrcoef(E, ideal)[0, 1]), "mean_abs_log2_err": float(np.abs(E - np.clip(ideal, -1, 1)).mean()),
            "obj_mass_in_gt": float(np.mean(mass)), "samples_in_gt": float(np.mean(inbox)),
            "obj_entropy": float(np.mean(ent)), "mean_scale_by_size": bands}


def load_split(T, items, root):
    xs = [load_rgb(os.path.join(root, it["key"] + ".jpg")) for it in items]
    gts = [torch.tensor(T[it["key"]]["gt"], dtype=torch.float32).reshape(-1, 5) for it in items]
    igs = [torch.tensor(T[it["key"]]["ignore"], dtype=torch.float32).reshape(-1, 4) for it in items]
    return xs, gts, igs, [it["label"] for it in items]


# ----------------------------------------------------------------- commands
def cmd_train(args, dev):
    T = json.load(open(args.targets))
    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    tr_items, ho_items, _ = load_splits(args.dataset_json, args.splits, args.labels, data_root=args.data)
    train = AugDet(root, tr_items, T["train"], train=True, seed=args.seed, r_max=args.zoom_max)
    hx, hg, hi, hl = load_split(T["train"], ho_items, root)
    print(f"train {len(tr_items)} held-out {len(ho_items)}", flush=True)
    K = len(full.classes)
    model = PyramidDet(K, n_patches=args.n_patches, trunk=args.trunk, sparse_patch=args.sparse_patch,
                       trunk_weights=getattr(args, "trunk_weights", None)).to(dev)
    print(f"{K} classes (incl. background)", flush=True)
    if args.init:
        sd = torch.load(args.init, map_location=dev)
        parts = ("",) if args.init_parts == "all" else tuple(args.init_parts.split(","))     # "" prefixes every key
        keep = {k: v for k, v in sd.items() if k.startswith(parts)}
        missing, unexpected = model.load_state_dict(keep, strict=False)
        assert not unexpected, unexpected
        print(f"initialized {sorted({k.split('.')[0] for k in keep})} from {args.init}", flush=True)
    if args.finetune_trunk:
        model.feature.set_finetune(True, grad_checkpoint=not args.no_grad_checkpoint)
    trunk_params = [p for p in model.feature.trunk.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("feature.trunk")]
    params = head_params + trunk_params
    print(f"trainable parameters: {sum(p.numel() for p in params)} (head {sum(p.numel() for p in head_params)}, "
          f"trunk {sum(p.numel() for p in trunk_params)})", flush=True)
    groups = [{"params": head_params, "lr": args.lr}] + ([{"params": trunk_params, "lr": args.trunk_lr}] if trunk_params else [])
    opt = torch.optim.Adam(groups, lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.75 * args.epochs)], 0.1)
    loader = ThreadedLoader(IndexedCrops(train), args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
    os.makedirs(args.output, exist_ok=True)
    history, best = [], None
    for epoch in range(args.epochs):
        train.set_epoch(epoch); t0 = time.time(); agg = {}; nb = 0
        for x, idx in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0
            loss, st = det_loss(model, x, batch_targets(train, idx, dev), N=args.n_patches)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            for k, v in st.items():
                agg[k] = agg.get(k, 0) + v
            nb += 1
            if args.max_steps and nb >= args.max_steps:
                break
        sched.step()
        rec = {"epoch": epoch, **{k: v / nb for k, v in agg.items()}, "seconds": time.time() - t0}
        msg = (f"epoch {epoch:4d}  obj {rec['obj']:.4f}  q {rec['q']:.3f}  cls {rec['cls']:.4f}  reg {rec['reg']:.4f}  "
               f"cls_err {rec['cls_err']:.3f}  pos/img {rec['pos'] / args.batch_size:.1f}  mc_pos/img {rec['mc_pos'] / args.batch_size:.2f}  {rec['seconds']:.0f}s")
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            ev16 = evaluate(model, hx, hg, hi, hl, dev, N=16, T=args.select_T, n_cls=K - 1)
            ev64 = evaluate(model, hx, hg, hi, hl, dev, N=64, T=args.select_T, n_cls=K - 1)
            sp = scale_position_stats(model, hx, hg, dev, T=args.select_T)
            drop = ("top", "dets")
            rec["held"] = {"N16": {k: v for k, v in ev16.items() if k not in drop}, "N64": {k: v for k, v in ev64.items() if k not in drop}, "stats": sp}
            msg += (f"\n      held mAP@0.5 N16 {ev16['mAP']:.3f} N64 {ev64['mAP']:.3f} | anchor recall N16 {ev16['anchor_recall']:.2f} "
                    f"N64 {ev64['anchor_recall']:.2f} | img err N16 {ev16['image_error']:.3f} presence {ev16['presence_error']:.3f} cls {ev16['class_error_signal']:.3f} | scale corr {sp['scale_corr']:.2f} "
                    f"|err| {sp['mean_abs_log2_err']:.2f} obj-in-GT {sp['obj_mass_in_gt']:.2f} samples-in-GT {sp['samples_in_gt']:.2f} "
                    f"H(obj) {sp['obj_entropy']:.2f} | bands " + " ".join(f"{k}:{v:.2f}" for k, v in sp["mean_scale_by_size"].items()))
            path = os.path.join(args.output, f"weights_e{epoch + 1:03d}.pt"); save_ckpt(model, path)
            if best is None or ev16["mAP"] > best[0]:
                best = (ev16["mAP"], path, epoch + 1)
        history.append(rec); print(msg, flush=True)
        json.dump({"args": vars(args), "history": history, "best": best}, open(os.path.join(args.output, "history.json"), "w"), indent=1)
    print(f"best held-out checkpoint: epoch {best[2]} (mAP N16 {best[0]:.4f})", flush=True)
    json.dump({"best_epoch": best[2], "best_path": best[1], "best_held_mAP_N16": best[0]},
              open(os.path.join(args.output, "selection.json"), "w"), indent=1)
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train"])
    ap.add_argument("--data", default="data/mtsd_sl_1280")
    ap.add_argument("--dataset_json", default="mtsd_speedlimits.json")
    ap.add_argument("--targets", default="det_targets.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--init_parts", default="head.,classifier.",
                    help="comma-separated key prefixes to load from --init, or 'all'")
    ap.add_argument("--finetune_trunk", action="store_true", help="also train the DINOv3 trunk (lr --trunk_lr)")
    ap.add_argument("--trunk_lr", type=float, default=1e-5)
    ap.add_argument("--no_grad_checkpoint", action="store_true", help="fine-tuning without activation recomputation")
    ap.add_argument("--max_steps", type=int, default=0, help="stop each epoch after this many steps (smoke tests)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n_patches", type=int, default=16)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--splits", default=None, help="split directory from select_images.py with train/heldout/test.csv (default splits/<task>_seed0)")
    ap.add_argument("--labels", default=None, help="key,label CSV from select_images.py (default labels/<task>.csv)")
    ap.add_argument("--zoom_max", type=float, default=1.6)
    ap.add_argument("--select_T", type=float, default=1.0, help="sampling temperature used for held-out checkpoint selection")
    ap.add_argument("--trunk", default="s1b2", choices=["s1b2", "s2b2", "yolov8s", "yolov8s_frozen"],
                    help="s1b2/s2b2: frozen DINOv3 trunk; yolov8s[_frozen]: YOLOv8s layers 0-4 (mc_yolo.py)")
    ap.add_argument("--trunk_weights", default=None, help="COCO yolov8s.pt for the yolov8s trunks")
    ap.add_argument("--sparse_patch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    add_dinov3_args(ap)
    args = ap.parse_args()
    set_dinov3(args.dinov3_repo, args.dinov3_weights)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    {"train": cmd_train}[args.command](args, "cuda")


if __name__ == "__main__":
    main()
