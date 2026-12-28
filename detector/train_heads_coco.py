"""Proposal network on the frozen COCO-pretrained YOLOv8s trunk (layers 0-4, never trained on MTSD): only the position
head and the scale MLP are trained (random initialization), with the checkpoint chosen by the held-out loss.
Ablation of the template detector: proposals, templates and reader all read the COCO features.

Usage: python train_heads_coco.py SPLIT [--epochs 40] [--out props_runs_coco]
Trunk 'yolov8s_frozen' (mc_yolo.YoloTrunk: requires_grad off, batch norm in inference mode with the COCO statistics);
checkpoints hold the heads only, and the loaders rebuild the COCO trunk from history.json (trunk, trunk_weights).
Same data, augmentation and losses as train_props.py (focal objectness + scale cross-entropy), Adam lr 3e-4 (x0.1 after
75% of the epochs), batch 8, gradient clip 5. Initialization: the selected train_props checkpoint of the partition.
After every epoch: the training loss (objectness + scale) on the 436 held-out images (no augmentation); the checkpoint with
the lowest held-out loss is kept. T is then chosen as in train_props.py (held-out window recall, T in {0.25,0.5,1,2}).
Writes {out}/sp{SPLIT}/ weights_eXXX.pt, history.json, selection.json (best_path, T) in the format read by the detector.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, argparse
import numpy as np, torch

MC = RP.MC
DATA = RP.IMAGES
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("split", type=int); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--out", default=os.path.join(HERE, "props_runs_coco"))
args = ap.parse_args()
OUT = os.path.join(os.path.abspath(args.out), f"sp{args.split}"); os.makedirs(OUT, exist_ok=True)
os.chdir(MC); sys.path.insert(0, MC); os.environ.setdefault("YOLO_OFFLINE", "1")
from torchvision.ops import sigmoid_focal_loss
from pyramid_det import PyramidDet, AugDet, assign, make_anchors, box_iou, batch_targets, load_split, DENSE, SIDES
from pyramid_ats import load_splits, save_ckpt, load_ckpt
from scale_ats import IndexedCrops
from train_mtsd import SpeedLimits, ThreadedLoader

dev = "cuda"; torch.manual_seed(100 + args.split); np.random.seed(100 + args.split)
TG = json.load(open("det_targets_allsl.json"))
full = SpeedLimits(DATA, "mtsd_allsl.json", "train"); K = len(full.classes)
root = os.path.join(DATA, "train"); SPLITS = f"splits/allsl_seed{args.split}"
tr_items, ho_items, _ = load_splits("mtsd_allsl.json", SPLITS, None, data_root=DATA)
train = AugDet(root, tr_items, TG["train"], train=True, seed=100 + args.split, r_max=1.6)
hx, hg, hi, hl = load_split(TG["train"], ho_items, root)
model = PyramidDet(K, n_patches=16, trunk="yolov8s_frozen", sparse_patch=192, trunk_weights="weights/yolo/yolov8s.pt").to(dev)
from mc_yolo import YoloTrunk, COCO
_ref = YoloTrunk(COCO).trunk.state_dict()
assert all(torch.equal(v.cpu(), _ref[k]) for k, v in model.feature.trunk.state_dict().items()), "trunk is not the COCO YOLOv8s"
for n, p in model.named_parameters():
    p.requires_grad_(n.startswith(("pos_head.", "scale_mlp.")))
params = [p for p in model.parameters() if p.requires_grad]
print(f"init random heads, COCO trunk frozen | trainable {sum(p.numel() for p in params)}", flush=True)
opt = torch.optim.Adam(params, lr=3e-4)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.75 * args.epochs)], 0.1)
loader = ThreadedLoader(IndexedCrops(train), 8, shuffle=True, workers=8, seed=100 + args.split)


def dense(x):
    with torch.no_grad():                                   # frozen trunk: features exactly as in the templates
        x = model.linear_transform(x); B, _, H, W = x.shape
        maps = model.level_maps(x, DENSE)
    fused = model.fused_grid(maps, H, W)
    return model.pos_head(fused)[:, 0], model.log_q_grid(fused), H, W


def losses(x, targets):
    o, lq, H, W = dense(x); B, h, w = o.shape; S = len(SIDES)
    anc = make_anchors(H, W, x.device).reshape(-1, 4)
    obj_t = torch.zeros(B, h, w, device=x.device); obj_m = torch.ones(B, h, w, device=x.device); q_terms = []
    for b, (gt, ign) in enumerate(targets):
        labels, match, miou = assign(anc, gt, ign)
        L = labels.view(S, h, w); posc = (L > 0).any(0); ignc = (L < 0).any(0) & ~posc
        obj_t[b] = posc.float(); obj_m[b] = (~ignc).float()
        if posc.any():
            wts = (miou.view(S, h, w) * (L > 0)).permute(1, 2, 0)[posc]
            q_terms.append(-((wts / wts.sum(1, keepdim=True)) * lq[b][posc]).sum(1))
    l_obj = (sigmoid_focal_loss(o, obj_t, alpha=0.25, gamma=2.0, reduction="none") * obj_m).sum() / obj_t.sum().clamp_min(1.0)
    l_q = torch.cat(q_terms).mean() if q_terms else o.new_zeros(())
    return l_obj, l_q


@torch.no_grad()
def heldout_loss():
    model.eval(); so = sq = 0.0; n = 0
    for x, g, ig in zip(hx, hg, hi):
        xt = torch.from_numpy(np.array(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        lo, lq_ = losses(xt, [(g.to(dev), ig.to(dev))])
        so += float(lo); sq += float(lq_); n += 1
    model.train(); return so / n, sq / n


KS = (3, 10, 30, 100, 300); TS = (0.25, 0.5, 1.0, 2.0)


@torch.no_grad()
def heldout_recall(Ts):
    model.eval(); hit = {T: np.zeros(len(KS)) for T in Ts}; n = 0
    for x, g in zip(hx, hg):
        if not len(g):
            continue
        xt = torch.from_numpy(np.array(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        o, lq, H, W = dense(xt); _, h, w = o.shape
        iou = box_iou(make_anchors(H, W, dev).reshape(-1, 4), g.to(dev)[:, :4])
        for T in Ts:
            pi = (torch.softmax(o.reshape(1, -1) / T, -1).reshape(1, h, w)[..., None] * lq.exp()).permute(0, 3, 1, 2).reshape(-1)
            best = torch.cummax(iou[pi.topk(max(KS)).indices], 0).values
            hit[T] += np.array([float((best[k - 1] >= 0.5).sum()) for k in KS])
        n += len(g)
    model.train(); return {T: hit[T] / max(n, 1) for T in Ts}


lo0, lq0 = heldout_loss(); history = [dict(epoch=-1, held_obj=lo0, held_q=lq0)]; best = (lo0 + lq0, None, 0)
print(f"start held-out obj {lo0:.4f} q {lq0:.4f}", flush=True)
for epoch in range(args.epochs):
    train.set_epoch(epoch); t0 = time.time(); ao = aq = 0.0; nb = 0; model.train()
    for x, idx in loader:
        x = x.to(dev, non_blocking=True).float() / 255.0
        lo, lq_ = losses(x, batch_targets(train, idx, dev)); loss = lo + lq_
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        ao += float(lo); aq += float(lq_); nb += 1
        if args.max_steps and nb >= args.max_steps:
            break
    sched.step()
    ho, hq = heldout_loss()
    path = os.path.join(OUT, f"weights_e{epoch + 1:03d}.pt"); save_ckpt(model, path)
    if ho + hq < best[0]:
        best = (ho + hq, path, epoch + 1)
    history.append(dict(epoch=epoch, obj=ao / nb, q=aq / nb, held_obj=ho, held_q=hq, seconds=time.time() - t0))
    print(f"epoch {epoch:3d} obj {ao / nb:.4f} q {aq / nb:.3f} | held obj {ho:.4f} q {hq:.4f} | {time.time() - t0:.0f}s", flush=True)
    json.dump({"args": {"trunk": "yolov8s_frozen", "sparse_patch": 192, "trunk_weights": "weights/yolo/yolov8s.pt", "splits": SPLITS, "labels": None,
                        "init": "random heads", "epochs": args.epochs, "stage": "heads only, COCO trunk frozen"},
               "history": history, "best": best}, open(os.path.join(OUT, "history.json"), "w"), indent=1)
assert best[1] is not None, "no epoch improved on the random initialization"
load_ckpt(model, best[1], dev)
assert all(torch.equal(v.cpu(), _ref[k]) for k, v in model.feature.trunk.state_dict().items()), "trunk changed during training"
rT = heldout_recall(TS); Tbest = max(TS, key=lambda T: rT[T].mean())
json.dump({"best_epoch": best[2], "best_path": best[1], "best_held_loss": best[0], "T": Tbest,
           "held_recall_by_T": {str(T): dict(zip(map(str, KS), rT[T].tolist())) for T in TS}},
          open(os.path.join(OUT, "selection.json"), "w"), indent=1)
print(f"best epoch {best[2]} held-out loss {best[0]:.4f}; T {Tbest}: " + " ".join(f"T={T}:{rT[T].mean():.4f}" for T in TS), flush=True)
print("DONE", flush=True)
