"""Proposal network for the template detector: YOLOv8s layers 0-4 (COCO init., fine-tuned) at three image scales and two
small heads, trained with two losses only (no window head, classifier, box regressor or sampling).

Usage: python train_props.py SPLIT [--epochs 40] [--max_steps N] [--out props_runs]
Architecture: the dense part of mclvs/pyramid_det.PyramidDet with trunk 'yolov8s' (image linear transform; trunk at
f = 1, 0.71, 0.5, each padded by 32 px; maps sampled at the centers of an 8-px grid and concatenated; position head ->
objectness logit o_ij; scale MLP -> q(k | i, j) over five square windows of 32, 45, 64, 90, 128 px).
Anchor labels (as pyramid_det.assign): IoU >= 0.5 with a sign -> positive, the best anchor of each sign positive if
IoU >= 0.3, 0.3 <= IoU < 0.5 or mostly inside an ignore box -> ignored, otherwise background.
Losses: sigmoid focal loss (alpha 0.25, gamma 2) on o_ij with target 1 at cells that hold a positive anchor at some scale
(cells with only ignored anchors masked), normalized by the number of positive cells; cross-entropy of q(.|i,j) toward
the IoU-weighted distribution of the positive scales at positive cells.
Training: training images of partition SPLIT (splits/allsl_seed{SPLIT}); random crop-and-zoom (up to 1.6x) and photometric
augmentation (pyramid_ats.AugFull); Adam, lr 3e-4 for heads and trunk, x0.1 after 75% of the epochs; batch 8; gradient
clip 5. Every 5 epochs: held-out window recall (fraction of signs covered at IoU >= 0.5 by one of the K windows with
the highest pi = softmax(o/T) q, for K = 3, 10, 30, 100, 300), averaged over K; the best checkpoint is kept, and T is then
chosen on the held-out images from {0.25, 0.5, 1, 2} by the same criterion.
Writes {out}/sp{SPLIT}/: weights_eXXX.pt, history.json, selection.json (best_path, T) in the format of the MC runs.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn.functional as F

MC = RP.MC
DATA = RP.IMAGES
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("split", type=int); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--out", default=os.path.join(HERE, "props_runs")); ap.add_argument("--eval_every", type=int, default=5)
ap.add_argument("--batch_size", type=int, default=8); ap.add_argument("--workers", type=int, default=8)
args = ap.parse_args()
OUT = os.path.join(os.path.abspath(args.out), f"sp{args.split}"); os.makedirs(OUT, exist_ok=True)
os.chdir(MC); sys.path.insert(0, MC); os.environ.setdefault("YOLO_OFFLINE", "1")
from torchvision.ops import sigmoid_focal_loss
from pyramid_det import PyramidDet, AugDet, assign, make_anchors, box_iou, batch_targets, load_split, DENSE, SIDES
from pyramid_ats import load_splits, save_ckpt
from scale_ats import IndexedCrops
from train_mtsd import SpeedLimits, ThreadedLoader

dev = "cuda"; torch.manual_seed(args.split); np.random.seed(args.split)
TG = json.load(open("det_targets_allsl.json"))
full = SpeedLimits(DATA, "mtsd_allsl.json", "train"); K = len(full.classes)
root = os.path.join(DATA, "train")
SPLITS = f"splits/allsl_seed{args.split}"
tr_items, ho_items, _ = load_splits("mtsd_allsl.json", SPLITS, None, data_root=DATA)
train = AugDet(root, tr_items, TG["train"], train=True, seed=args.split, r_max=1.6)
hx, hg, hi, hl = load_split(TG["train"], ho_items, root)
print(f"train {len(tr_items)} held-out {len(ho_items)}", flush=True)
model = PyramidDet(K, n_patches=16, trunk="yolov8s", sparse_patch=192, trunk_weights="weights/yolo/yolov8s.pt").to(dev)
model.feature.set_finetune(True, grad_checkpoint=True)
UNUSED = ("head.", "classifier.", "regressor.", "l2.")
params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(UNUSED)]
for n, p in model.named_parameters():
    if n.startswith(UNUSED):
        p.requires_grad_(False)
n_trunk = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("feature.trunk"))
print(f"trainable parameters {sum(p.numel() for p in params)} (trunk {n_trunk})", flush=True)
opt = torch.optim.Adam(params, lr=3e-4)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.75 * args.epochs)], 0.1)
loader = ThreadedLoader(IndexedCrops(train), args.batch_size, shuffle=True, workers=args.workers, seed=args.split)


def dense(x):
    x = model.linear_transform(x); B, _, H, W = x.shape
    fused = model.fused_grid(model.level_maps(x, DENSE), H, W)
    return model.pos_head(fused)[:, 0], model.log_q_grid(fused), H, W


def prop_loss(x, targets):
    o, lq, H, W = dense(x)
    B, h, w = o.shape; S = len(SIDES)
    anc = make_anchors(H, W, x.device).reshape(-1, 4)
    obj_t = torch.zeros(B, h, w, device=x.device); obj_m = torch.ones(B, h, w, device=x.device); q_terms = []
    for b, (gt, ign) in enumerate(targets):
        labels, match, miou = assign(anc, gt, ign)
        L = labels.view(S, h, w)
        posc = (L > 0).any(0); ignc = (L < 0).any(0) & ~posc
        obj_t[b] = posc.float(); obj_m[b] = (~ignc).float()
        if posc.any():
            wts = (miou.view(S, h, w) * (L > 0)).permute(1, 2, 0)[posc]
            q_terms.append(-((wts / wts.sum(1, keepdim=True)) * lq[b][posc]).sum(1))
    l_obj = (sigmoid_focal_loss(o, obj_t, alpha=0.25, gamma=2.0, reduction="none") * obj_m).sum() / obj_t.sum().clamp_min(1.0)
    l_q = torch.cat(q_terms).mean() if q_terms else o.new_zeros(())
    return l_obj + l_q, {"obj": float(l_obj), "q": float(l_q)}


KS = (3, 10, 30, 100, 300); TS = (0.25, 0.5, 1.0, 2.0)


@torch.no_grad()
def heldout_recall(Ts=(1.0,)):
    """Fraction of held-out signs covered (IoU >= 0.5) by the top-K windows by pi, per T and K."""
    model.eval(); hit = {T: np.zeros(len(KS)) for T in Ts}; n = 0
    for x, g in zip(hx, hg):
        xt = torch.from_numpy(np.asarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        o, lq, H, W = dense(xt); _, h, w = o.shape
        anc = make_anchors(H, W, dev).reshape(-1, 4)                        # (S*h*w) in (k, i, j) order
        g = g.to(dev)
        if not len(g):
            continue
        iou = box_iou(anc, g[:, :4])                                        # (S*h*w, n)
        for T in Ts:
            pi = (torch.softmax(o.reshape(1, -1) / T, -1).reshape(1, h, w)[..., None] * lq.exp()).permute(0, 3, 1, 2).reshape(-1)
            order = pi.topk(max(KS)).indices
            best = torch.cummax(iou[order], 0).values                       # (300, n) best IoU among the first r windows
            hit[T] += np.array([float((best[k - 1] >= 0.5).sum()) for k in KS])
        n += len(g)
    model.train()
    return {T: hit[T] / max(n, 1) for T in Ts}


history, best = [], None
for epoch in range(args.epochs):
    train.set_epoch(epoch); t0 = time.time(); agg = {"obj": 0.0, "q": 0.0}; nb = 0; model.train()
    for x, idx in loader:
        x = x.to(dev, non_blocking=True).float() / 255.0
        loss, st = prop_loss(x, batch_targets(train, idx, dev))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        for k_, v in st.items():
            agg[k_] += v
        nb += 1
        if args.max_steps and nb >= args.max_steps:
            break
    sched.step()
    rec = {"epoch": epoch, **{k_: v / nb for k_, v in agg.items()}, "seconds": time.time() - t0}
    msg = f"epoch {epoch:3d} obj {rec['obj']:.4f} q {rec['q']:.3f} {rec['seconds']:.0f}s"
    if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
        r = heldout_recall()[1.0]; rec["held_recall"] = dict(zip(map(str, KS), r.tolist())); rec["held_ar"] = float(r.mean())
        path = os.path.join(OUT, f"weights_e{epoch + 1:03d}.pt"); save_ckpt(model, path)
        if best is None or rec["held_ar"] > best[0]:
            best = (rec["held_ar"], path, epoch + 1)
        msg += f" | held recall@{KS} {np.round(r, 3).tolist()} AR {rec['held_ar']:.4f}"
    history.append(rec); print(msg, flush=True)
    json.dump({"args": {"trunk": "yolov8s", "sparse_patch": 192, "trunk_weights": "weights/yolo/yolov8s.pt", "splits": SPLITS,
                        "labels": None, "epochs": args.epochs, "loss": "focal objectness + scale CE"}, "history": history, "best": best},
              open(os.path.join(OUT, "history.json"), "w"), indent=1)
from pyramid_ats import load_ckpt
load_ckpt(model, best[1], dev)
rT = heldout_recall(TS); Tbest = max(TS, key=lambda T: rT[T].mean())
json.dump({"best_epoch": best[2], "best_path": best[1], "best_held_ar": best[0], "T": Tbest,
           "held_recall_by_T": {str(T): dict(zip(map(str, KS), rT[T].tolist())) for T in TS}},
          open(os.path.join(OUT, "selection.json"), "w"), indent=1)
print(f"best epoch {best[2]} AR {best[0]:.4f}; T {Tbest}: " + " ".join(f"T={T}:{rT[T].mean():.4f}" for T in TS), flush=True)
print("DONE", flush=True)
