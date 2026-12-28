#!/usr/bin/env python
"""Single-scale (f = 1) counterpart of pyramid_det.PyramidDet, with and without Monte Carlo sampling.

Same frozen stride-8 DINOv3 trunk (s2b2), same 8x8 window head, classifier and box regressor, but only
the native-resolution level (64 px window). There is no scale latent: q is the point mass on the single
scale. Because a 64 px anchor cannot reach IoU 0.3 with signs under ~35 px, cells are assigned by
*translated IoU*: the IoU between a box and the same box moved to the cell center (size-free).

mode "mc":    objectness over cells -> N MC samples; window CE on positives + MC samples + random
              negatives (exactly the 5-scale recipe, S = 1). Inference: N samples or exhaustive.
mode "dense": no objectness, no sampling; classifier + regressor at every cell, sigmoid focal loss over
              all cells (RetinaNet-style); inference at every cell.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, sigmoid_focal_loss

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pyramid_ats import heldout_split, load_splits, grid_centers, load_ckpt, save_ckpt, sample_map
from pyramid_det import PyramidDet, AugDet, batch_targets, encode, decode, evaluate, load_split
from scale_ats import IndexedCrops
from train_mtsd import SpeedLimits, ThreadedLoader, add_dinov3_args, set_dinov3

LEVEL = 2          # index of f = 1 in pyramid_ats.LEVELS
SIDE = 64.0        # window / anchor side at f = 1 (original px)


def make_anchors1(H, W, dev):
    """(h*w, 4) anchors y0, x0, y1, x1 of side 64 at the grid centers, flattened (h, w)."""
    ys, xs = grid_centers(H, W, dev)
    cy = ys.view(-1, 1).expand(-1, len(xs)); cx = xs.view(1, -1).expand(len(ys), -1)
    return torch.stack([cy - SIDE / 2, cx - SIDE / 2, cy + SIDE / 2, cx + SIDE / 2], -1).reshape(-1, 4)


def translated_iou(H, W, boxes, dev):
    """(h*w, n) IoU between each box and the same box translated to each cell center."""
    ys, xs = grid_centers(H, W, dev)
    if not len(boxes):
        return torch.zeros(len(ys) * len(xs), 0, device=dev)
    bh, bw = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cy, cx = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    oy = (bh[None] - (ys[:, None] - cy[None]).abs()).clamp_min(0)          # (h, n)
    ox = (bw[None] - (xs[:, None] - cx[None]).abs()).clamp_min(0)          # (w, n)
    inter = oy[:, None, :] * ox[None, :, :]                                 # (h, w, n)
    a = (bh * bw)[None, None]
    return (inter / (2 * a - inter)).reshape(-1, len(boxes))


def assign_center(H, W, gt, ign, dev, pos_iou=0.5, neg_iou=0.3):
    """labels (K,) in {-1, 0, 1..C}, match (K,), miou (K,) for the K = h*w cells."""
    K = (H // 8) * (W // 8)
    labels = torch.zeros(K, dtype=torch.long, device=dev)
    match = torch.full((K,), -1, dtype=torch.long, device=dev); miou = torch.zeros(K, device=dev)
    if len(gt):
        iou = translated_iou(H, W, gt[:, :4], dev)
        miou, match = iou.max(1)
        labels[(miou >= neg_iou) & (miou < pos_iou)] = -1
        pos = miou >= pos_iou
        best = iou.argmax(0)                                                # best cell per GT, always positive
        pos[best] = True; match[best] = torch.arange(len(gt), device=dev)
        labels[pos] = gt[match[pos], 4].long()
    if len(ign):
        ii = translated_iou(H, W, ign, dev).max(1).values
        labels[(ii >= neg_iou) & (labels == 0)] = -1
    return labels, match, miou


class SingleDet(PyramidDet):
    def __init__(self, n_classes=31, mode="mc", hidden=64, trunk="s2b2", sparse_patch=192, **kw):
        super().__init__(n_classes, trunk=trunk, sparse_patch=sparse_patch, **kw)
        self.mode = mode
        del self.scale_mlp
        if mode == "mc":
            self.pos_head = nn.Sequential(
                nn.Conv2d(self.feat, hidden, 1), nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
                nn.Conv2d(hidden, 1, 1))
            with torch.no_grad():
                self.pos_head[-1].bias.fill_(-math.log(99.0))
        else:
            del self.pos_head
            with torch.no_grad():
                self.classifier.bias[1:].fill_(-math.log(99.0))             # focal-loss prior 0.01

    def proposals(self, x):
        B, _, H, W = x.shape
        m, (fy, fx) = self.level_maps(x, (LEVEL,))[LEVEL]
        hmaps = {LEVEL: (self.head(m), fy, fx)}
        if self.mode != "mc":
            return None, None, hmaps
        ys, xs = grid_centers(H, W, x.device)
        Y = ys.view(1, -1, 1).expand(B, -1, len(xs)); X = xs.view(1, 1, -1).expand(B, len(ys), -1)
        fused = sample_map(m, self.fc(Y, fy), self.fc(X, fx)).permute(0, 3, 1, 2)
        o = self.pos_head(fused)[:, 0]
        lq = torch.zeros(*o.shape, 1, device=x.device)                      # q = point mass on f = 1
        return o, lq, hmaps

    def window_feats(self, x, hmaps, kij, H, W):
        k2 = kij.clone(); k2[:, 1] = LEVEL
        return super().window_feats(x, hmaps, k2, H, W)

    def dense_feats(self, hmaps, H, W, dev):
        hm, fy, fx = hmaps[LEVEL]
        B = hm.shape[0]
        ys, xs = grid_centers(H, W, dev)
        Y = ys.view(1, -1, 1).expand(B, -1, len(xs)); X = xs.view(1, 1, -1).expand(B, len(ys), -1)
        return self.head_at(hm, fy, fx, Y, X)                               # (B, h, w, D)

    def probs(self, logit):
        if self.mode == "dense":
            return torch.sigmoid(logit[:, 1:])
        return torch.softmax(logit, -1)[:, 1:]

    @torch.no_grad()
    def detect(self, x, N=16, exhaustive=False, score_min=0.01, nms_iou=0.5, max_det=100, T=1.0, pre_nms=2000):
        x = self.linear_transform(x)
        B, _, H, W = x.shape
        o, lq, hmaps = self.proposals(x)
        anc = make_anchors1(H, W, x.device)
        h, w = H // 8, W // 8
        allc = exhaustive or self.mode == "dense"
        dense = self.dense_feats(hmaps, H, W, x.device) if allc else None
        out = []
        for b in range(B):
            if allc:
                cells = torch.arange(h * w, device=x.device); feats = dense[b].reshape(h * w, -1)
            else:
                kij = torch.unique(self.draw(o[b:b + 1], lq[b:b + 1], N, floor=0.0, T=T)[0], dim=0)
                cells = kij[:, 1] * w + kij[:, 2]
                feats = self.window_feats(x[b:b + 1], {k: (v[0][b:b + 1], v[1], v[2]) for k, v in hmaps.items()},
                                          torch.cat([torch.zeros_like(kij[:, :1]), kij], 1), H, W)
            logit, reg = self.heads(feats)
            sc, cl = self.probs(logit).max(1); cl = cl + 1
            keep = (sc >= score_min).nonzero().flatten()
            if len(keep) > pre_nms:
                keep = keep[sc[keep].topk(pre_nms).indices]
            a = anc[cells]
            boxes = decode(a[keep], reg[keep]); sc, cl = sc[keep], cl[keep]
            k2 = batched_nms(boxes[:, [1, 0, 3, 2]], sc, cl, nms_iou)[:max_det]
            out.append({"boxes": boxes[k2], "scores": sc[k2], "classes": cl[k2], "anchors": a})
        return out


def loss_mc(model, x, targets, N=16, n_rand=16, max_pos=64):
    x = model.linear_transform(x)
    B, _, H, W = x.shape
    o, lq, hmaps = model.proposals(x)
    h, w = o.shape[1:]
    anc = make_anchors1(H, W, x.device)
    with torch.no_grad():
        mc = model.draw(o.detach(), lq, N)
    obj_t = torch.zeros(B, h, w, device=x.device); obj_m = torch.ones(B, h, w, device=x.device)
    sel_all, lab_all, reg_t, reg_idx = [], [], [], []
    st = {"pos": 0, "neg": 0, "mc_pos": 0}
    for b, (gt, ign) in enumerate(targets):
        labels, match, _ = assign_center(H, W, gt, ign, x.device)
        obj_t[b] = (labels > 0).float().view(h, w); obj_m[b] = (labels >= 0).float().view(h, w)
        pos = (labels > 0).nonzero().flatten()
        if len(pos) > max_pos:
            pos = pos[torch.randperm(len(pos), device=x.device)[:max_pos]]
        flat_mc = mc[b, :, 1] * w + mc[b, :, 2]
        mcs = flat_mc[labels[flat_mc] >= 0].unique()
        bg = (labels == 0).nonzero().flatten()
        rnd = bg[torch.randint(0, len(bg), (n_rand,), device=x.device)] if len(bg) else bg
        sel = torch.unique(torch.cat([pos, mcs, rnd]))
        st["pos"] += len(pos); st["neg"] += int((labels[sel] == 0).sum()); st["mc_pos"] += int((labels[mcs] > 0).sum())
        sel_all.append(torch.stack([torch.full_like(sel, b), torch.zeros_like(sel), sel // w, sel % w], 1))
        lab_all.append(labels[sel])
        isp = labels[sel] > 0
        if isp.any():
            reg_idx.append(sum(len(l) for l in lab_all) - len(sel) + isp.nonzero().flatten())
            reg_t.append(encode(anc[sel[isp]], gt[match[sel[isp]], :4]))
    kij = torch.cat(sel_all); lab = torch.cat(lab_all)
    logit, reg = model.heads(model.window_feats(x, hmaps, kij, H, W))
    l_cls = F.cross_entropy(logit, lab)
    l_reg = (F.smooth_l1_loss(reg[torch.cat(reg_idx)], torch.cat(reg_t), beta=1 / 9, reduction="sum")
             / max(1, len(torch.cat(reg_idx)))) if reg_idx else logit.new_zeros(())
    l_obj = (sigmoid_focal_loss(o, obj_t, alpha=0.25, gamma=2.0, reduction="none") * obj_m).sum() / obj_t.sum().clamp_min(1.0)
    st.update({"obj": l_obj.item(), "cls": l_cls.item(), "reg": l_reg.item(),
               "cls_err": float((logit.argmax(1) != lab).float().mean())})
    return l_obj + l_cls + l_reg, st


def loss_dense(model, x, targets, **_):
    x = model.linear_transform(x)
    B, _, H, W = x.shape
    _, _, hmaps = model.proposals(x)
    feats = model.dense_feats(hmaps, H, W, x.device).reshape(-1, model.head.c3.out_channels)
    anc = make_anchors1(H, W, x.device); K = anc.shape[0]
    labs, rt, ri = [], [], []
    for b, (gt, ign) in enumerate(targets):
        labels, match, _ = assign_center(H, W, gt, ign, x.device)
        labs.append(labels)
        p = (labels > 0).nonzero().flatten()
        if len(p):
            ri.append(b * K + p); rt.append(encode(anc[p], gt[match[p], :4]))
    lab = torch.cat(labs)
    logit, reg = model.heads(feats)
    valid = lab >= 0
    C = logit.shape[1] - 1
    tgt = torch.zeros(len(lab), C, device=x.device)
    posm = lab > 0
    tgt[posm.nonzero().flatten(), lab[posm] - 1] = 1.0
    npos = posm.sum().clamp_min(1).float()
    l_cls = sigmoid_focal_loss(logit[valid][:, 1:], tgt[valid], alpha=0.25, gamma=2.0, reduction="sum") / npos
    l_reg = (F.smooth_l1_loss(reg[torch.cat(ri)], torch.cat(rt), beta=1 / 9, reduction="sum") / npos) if ri else logit.new_zeros(())
    with torch.no_grad():
        err = float((logit[posm][:, 1:].argmax(1) + 1 != lab[posm]).float().mean()) if posm.any() else 0.0
        fp = float((torch.sigmoid(logit[lab == 0][:, 1:]).max(1).values > 0.5).float().mean())
    return l_cls + l_reg, {"pos": int(posm.sum()), "neg": int((lab == 0).sum()), "mc_pos": 0, "obj": 0.0,
                           "cls": l_cls.item(), "reg": l_reg.item(), "cls_err": err, "bg_fp": fp}


@torch.no_grad()
def position_stats(model, xs, gts, dev, N=16, T=1.0):
    """MC mode: objectness mass inside GT boxes, fraction of MC samples inside a GT box, entropy."""
    if model.mode != "mc":
        return {}
    model.eval(); mass, inbox, ent = [], [], []
    for x, g in zip(xs, gts):
        if not len(g):
            continue
        xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        H, W = xt.shape[-2:]
        o, lq, _ = model.proposals(model.linear_transform(xt))
        p = torch.softmax(o.reshape(-1) / T, 0).reshape(o.shape[1:])
        ent.append(float(-(p * torch.log(p + 1e-12)).sum()))
        ys, xs_ = grid_centers(H, W, dev)
        inside = torch.zeros_like(p, dtype=torch.bool)
        for b in g.to(dev):
            inside |= ((ys >= b[0]) & (ys <= b[2]))[:, None] & ((xs_ >= b[1]) & (xs_ <= b[3]))[None, :]
        mass.append(float(p[inside].sum()))
        kij = model.draw(o, lq, N, floor=0.0, T=T)[0]
        inbox.append(float(inside[kij[:, 1], kij[:, 2]].float().mean()))
    model.train()
    return {"obj_mass_in_gt": float(np.mean(mass)), "samples_in_gt": float(np.mean(inbox)), "obj_entropy": float(np.mean(ent))}


def cmd_train(args, dev):
    T = json.load(open(args.targets))
    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    tr_items, ho_items, _ = load_splits(args.dataset_json, args.splits, args.labels, data_root=args.data)
    train = AugDet(root, tr_items, T["train"], train=True, seed=args.seed, r_max=args.zoom_max)
    hx, hg, hi, hl = load_split(T["train"], ho_items, root)
    K = len(full.classes)
    print(f"train {len(tr_items)} held-out {len(ho_items)} | {K} classes | mode {args.mode}", flush=True)
    model = SingleDet(K, mode=args.mode, n_patches=args.n_patches, trunk=args.trunk, trunk_weights=args.trunk_weights).to(dev)
    if args.finetune_trunk:
        model.feature.set_finetune(True)
    trunk_params = [p for p in model.feature.trunk.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("feature.trunk")]
    params = head_params + trunk_params
    print(f"trainable parameters: {sum(p.numel() for p in params)} (head {sum(p.numel() for p in head_params)}, "
          f"trunk {sum(p.numel() for p in trunk_params)})", flush=True)
    lossf = loss_mc if args.mode == "mc" else loss_dense
    opt = torch.optim.Adam([{"params": head_params, "lr": args.lr}]
                           + ([{"params": trunk_params, "lr": args.trunk_lr}] if trunk_params else []), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.75 * args.epochs)], 0.1)
    loader = ThreadedLoader(IndexedCrops(train), args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
    os.makedirs(args.output, exist_ok=True)
    history, best, step = [], None, 0
    for epoch in range(args.epochs):
        train.set_epoch(epoch); t0 = time.time(); agg = {}; nb = 0
        for x, idx in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0
            loss, st = lossf(model, x, batch_targets(train, idx, dev), N=args.n_patches)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            for k, v in st.items():
                agg[k] = agg.get(k, 0) + v
            nb += 1; step += 1
            if args.max_steps and step >= args.max_steps:
                break
        sched.step()
        rec = {"epoch": epoch, **{k: v / nb for k, v in agg.items()}, "seconds": time.time() - t0}
        msg = (f"epoch {epoch:4d}  obj {rec['obj']:.4f}  cls {rec['cls']:.4f}  reg {rec['reg']:.4f}  cls_err {rec['cls_err']:.3f}  "
               f"pos/img {rec['pos'] / args.batch_size:.1f}  mc_pos/img {rec['mc_pos'] / args.batch_size:.2f}  {rec['seconds']:.0f}s")
        last = epoch == args.epochs - 1 or (args.max_steps and step >= args.max_steps)
        if (epoch + 1) % args.save_every == 0 or last:
            ev16 = evaluate(model, hx, hg, hi, hl, dev, N=16, T=args.select_T, n_cls=K - 1)
            drop = ("top", "dets"); held = {"N16": {k: v for k, v in ev16.items() if k not in drop}}
            if args.mode == "mc":
                ev64 = evaluate(model, hx, hg, hi, hl, dev, N=64, T=args.select_T, n_cls=K - 1)
                held["N64"] = {k: v for k, v in ev64.items() if k not in drop}
                held["stats"] = position_stats(model, hx, hg, dev, T=args.select_T)
            rec["held"] = held
            msg += (f"\n      held mAP@0.5 {'N16' if args.mode == 'mc' else 'dense'} {ev16['mAP']:.3f}"
                    + (f" N64 {held['N64']['mAP']:.3f} samples-in-GT {held['stats']['samples_in_gt']:.2f}" if args.mode == "mc" else "")
                    + f" | box recall {ev16['box_recall']:.3f} | img err {ev16['image_error']:.3f}")
            path = os.path.join(args.output, f"weights_e{epoch + 1:03d}.pt"); save_ckpt(model, path)
            if best is None or ev16["mAP"] > best[0]:
                best = (ev16["mAP"], path, epoch + 1)
        history.append(rec); print(msg, flush=True)
        json.dump({"args": vars(args), "history": history, "best": best}, open(os.path.join(args.output, "history.json"), "w"), indent=1)
        if last:
            break
    json.dump({"best_epoch": best[2], "best_path": best[1], "best_held_mAP": best[0]},
              open(os.path.join(args.output, "selection.json"), "w"), indent=1)
    print(f"best held-out checkpoint: epoch {best[2]} (mAP {best[0]:.4f})\nDONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train"])
    ap.add_argument("--mode", choices=["mc", "dense"], required=True)
    ap.add_argument("--trunk", default="s2b2", choices=["s2b2", "s1b2", "yolov8s", "yolov8s_frozen"],
                    help="feature trunk: DINOv3 stride-8 (s2b2) / stride-4 (s1b2), or YOLOv8s layers 0-4 (mc_yolo.YoloTrunk)")
    ap.add_argument("--trunk_weights", default=None, help="checkpoint the trunk is initialized from (YOLO trunks: weights/yolo/yolov8s.pt)")
    ap.add_argument("--finetune_trunk", action="store_true", help="train the trunk as well, at --trunk_lr")
    ap.add_argument("--trunk_lr", type=float, default=3e-4, help="learning rate of the trunk when it is trained")
    ap.add_argument("--data", default="data/mtsd_allsl_1280")
    ap.add_argument("--dataset_json", default="mtsd_allsl.json")
    ap.add_argument("--targets", default="det_targets_allsl.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n_patches", type=int, default=16)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--splits", default=None, help="split directory from select_images.py with train/heldout/test.csv (default splits/<task>_seed0)")
    ap.add_argument("--labels", default=None, help="key,label CSV from select_images.py (default labels/<task>.csv)")
    ap.add_argument("--zoom_max", type=float, default=1.6)
    ap.add_argument("--select_T", type=float, default=0.5)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    add_dinov3_args(ap)
    args = ap.parse_args()
    set_dinov3(args.dinov3_repo, args.dinov3_weights)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    cmd_train(args, "cuda")


if __name__ == "__main__":
    main()
