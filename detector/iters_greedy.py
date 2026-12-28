"""Iteration ablation of the template detector: the greedy detector of tmpl30_greedy.py with --steps T fitting
iterations per family (T = 1..10; the paper uses 20), proposals in ITERS_PROPS (default props_c) and templates in ITERS_ROOT (default tmpl30_yolo_c, k{k}/templates_jit.pt),
template features from that trunk: C.prop_run(k) = PROP_RUNS/sp{k} (props_runs_coco for the frozen trunk; YOLOv8s layers 0-4,
batch norm frozen; T=20 reproduces the stored p4 greedy runs exactly).
Generated from tmpl30_greedy.py with only these path changes; boxes and fit-quality terms only (--patches_only is implied).
Usage: python iters_greedy.py SPLIT SET all --steps T --tmpl templates_jit.pt   (gpu env; writes ./iters/k{k}/greedy_{SET}_s{T}.npz)
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os as _os
_os.environ["TMPL30_FEAT"] = "yolo"
"""Greedy refine-and-suppress detector: proposal windows + self-aligning family templates.

Usage: python tmpl30_greedy.py SPLIT SET MODE [--draws 0,1,..] [--floor 0.005] [--rounds 15] [--steps 20] [--recrop 0] [--tmpl templates_anchor.pt] [--quick]
Per image, repeat: take the unsuppressed proposal window with the highest pi = p_T(i,j) q(k|i,j); stop if its
s = sigmoid(o_ij) q(k|i,j) < floor (so any higher stopping threshold is a prefix of this sequence); cut the 160-px
context crop around its anchor in the ORIGINAL image; fit the three family templates (round / white / yellow) for
STEPS iterations from the anchor (then, with --recrop R, R times: re-cut the crop around each family's current fit and
fit again); keep the box of the family with the lowest final residual energy; suppress every
remaining window whose anchor center lies inside that box or whose IoU with it is >= 0.3.
Recorded per refined candidate: img, round, window kij / anchor / o / lq / pi / mult, per-family E0, ET, drift,
iou_move, step, fit_box (letterbox frame), chosen family; plus
  train  -> the normalized full-box 26x24 feature patch at the chosen family's fitted pose (reader input, fp16)
  others -> log-posterior of tmpl30/k{k}/greedy_reader.pt on that patch.
Writes {ROOT}/k{k}/greedy_{SET}_{MODE}.npz (meta: floor, rounds, steps, recrop, tmpl).
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PY = HERE
import tmpl30_common as C
from tmpl30_space import Space, PH, PW
import feat_aam as FA
from aam_model import box_iou
from tmpl30_reader import Reader
from tmpl30_fit import Refiner, load_fits

dev = "cuda"
a = sys.argv; split, SET, MODE = int(a[1]), a[2], a[3]
opt = lambda n, d, f=float: f(a[a.index(n) + 1]) if n in a else d
FLOOR, ROUNDS, STEPS = opt("--floor", 0.005), opt("--rounds", 15, int), opt("--steps", 20, int)
RECROP = opt("--recrop", 0, int)                 # re-crops around the current fit (tmpl30_fit.Refiner); 0 = single anchor crop
quick = "--quick" in a
PATCHES_ONLY = True                             # boxes / fits only; RGB patches are cut later          # no reader, no feature patch: boxes / fits only (RGB patches cut later by tmpl30_patches.py)
KD = os.path.join(PY, os.environ.get("ITERS_ROOT", "tmpl30_yolo_c"), f"k{split}"); OUTK = os.path.join(os.getcwd(), "iters", f"k{split}"); os.makedirs(OUTK, exist_ok=True)
src = np.load(os.path.join(PY, os.environ.get("ITERS_PROPS", "props_c"), f"sp{split}_{SET}_{MODE}.npz"))
draws = [int(x) for x in a[a.index("--draws") + 1].split(",")] if "--draws" in a else \
    sorted({int(k.split("_")[0][1:]) for k in src.files if k.endswith("_pi")})
keys = src["keys"]; HW = C.image_sizes()

TFILE = sys.argv[sys.argv.index("--tmpl") + 1] if "--tmpl" in sys.argv else "templates_anchor.pt"
ck = torch.load(os.path.join(KD, TFILE), weights_only=False)
MU, W = ck["chan_mean"].to(dev), ck["chan_W"].to(dev)
FITS = load_fits(ck, dev)
FULL = Space(np.ones((PH, PW), bool)).to(dev)
import torch.nn as nn, torch.nn.functional as F, json
class P3Front(nn.Module):
    def __init__(self, split, up=2, weights="own", run=None):
        """weights = "own": the trunk of the split-k proposal network; "coco": the COCO-pretrained YOLOv8s layers 0-4 (same
        architecture and input transform, never trained on MTSD; reader ablation)."""
        super().__init__()
        cwd = os.getcwd(); os.chdir(C.MC); sys.path.insert(0, C.MC); os.environ.setdefault("YOLO_OFFLINE", "1")
        try:
            from pyramid_det import PyramidDet
            from pyramid_ats import load_ckpt
            run = run or C.prop_run(split)
            A = json.load(open(os.path.join(run, "history.json")))["args"]; sel = json.load(open(os.path.join(run, "selection.json")))
            K = len(json.load(open("mtsd_allsl.json"))["meta"]["classes"])
            m = PyramidDet(K, trunk=A["trunk"], sparse_patch=A["sparse_patch"], trunk_weights=A.get("trunk_weights"))
            load_ckpt(m, os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/"))), "cpu")
            if weights == "coco":
                from mc_yolo import YoloTrunk, COCO
                m.feature.trunk.load_state_dict(YoloTrunk(COCO).trunk.state_dict())
        finally:
            os.chdir(cwd)
        self.lt, self.feature, self.up = m.linear_transform, m.feature, up
        self.out_channels = m.feature.out_channels
        self.eval().requires_grad_(False); self.ft = 0

    def set_ft(self, n):
        """Fine-tune the last n trunk layers (batch norm stays in inference mode); n = 0: frozen."""
        self.ft = int(n); self.feature.finetune = self.ft > 0; self.feature.grad_checkpoint = False
        for mod in list(self.feature.trunk)[len(self.feature.trunk) - self.ft:] if self.ft else []:
            mod.requires_grad_(True)
        return self

    def train(self, mode=True):
        return super().train(False)                       # always inference mode (frozen batch norm)

    def forward(self, I):
        x = F.interpolate(I, scale_factor=self.up, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.set_grad_enabled(self.ft > 0 and torch.is_grad_enabled()):
            return self.feature.pooled(self.lt(x)).float()



FRONT_RUN = C.prop_run(split)   # the trunk the p3 templates were trained on (verified: E0 matches)
fe = P3Front(split, run=FRONT_RUN).to(dev)
reader = None
if SET != "train" and not PATCHES_ONLY:
    r = torch.load(os.path.join(KD, "greedy_reader.pt"), weights_only=False)
    reader = Reader().to(dev); reader.load_state_dict(r["state_dict"]); reader.eval()


REF = Refiner(fe, MU, W, FITS, steps=STEPS, recrop=RECROP, dev=dev)


@torch.no_grad()
def refine(images, boxes_orig):
    o = REF(images, boxes_orig)
    out = {k: o[k] for k in ("E0", "ET", "drift", "iou_move", "step", "fam")}
    if reader is not None or not PATCHES_ONLY:                  # feature-patch readers: full-box patch in crop 0
        pal = o["pose0"][torch.arange(len(images), device=dev), torch.as_tensor(o["fam"], device=dev)]
        N = FULL.to_image(FULL.normalize(FULL.sample(o["Fm0"], pal)))
        if reader is not None:
            out["lp"] = torch.log_softmax(reader(N), 1).float().cpu().numpy()
        else:
            out["N"] = N.half().cpu().numpy()
    torch.cuda.empty_cache()
    return out, o["box"]


def anchor_iou(anc, box):
    y0 = np.maximum(anc[:, 0], box[0]); x0 = np.maximum(anc[:, 1], box[1]); y1 = np.minimum(anc[:, 2], box[2]); x1 = np.minimum(anc[:, 3], box[3])
    inter = np.clip(y1 - y0, 0, None) * np.clip(x1 - x0, 0, None)
    ar = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (ar(anc) + ar(box) - inter)


res = {}; t0 = time.time()
for d in draws:
    img = src[f"d{d}_img"]; anc = src[f"d{d}_anchor"]; o = src[f"d{d}_o"]; lq = src[f"d{d}_lq"]; pi = src[f"d{d}_pi"]
    s_all = 1 / (1 + np.exp(-o)) * np.exp(lq)
    imgs = np.unique(img)
    if quick:
        imgs = imgs[::20]
    rows = {i: np.nonzero(img == i)[0] for i in imgs}            # already sorted by pi (descending) per image
    acc = {}; meta = []
    for c0 in range(0, len(imgs), 24):
        chunk = imgs[c0:c0 + 24]
        with ThreadPoolExecutor(12) as ex:
            A = dict(zip(chunk, ex.map(lambda i: np.asarray(C.load_image(str(keys[i]))), chunk)))
        alive = {i: np.ones(len(rows[i]), bool) for i in chunk}; done = set()
        for rnd in range(ROUNDS):
            batch = []
            for i in chunk:
                if i in done:
                    continue
                cand = np.nonzero(alive[i])[0]
                if not len(cand) or s_all[rows[i][cand[0]]] < FLOOR:
                    done.add(i); continue
                batch.append((i, rows[i][cand[0]], cand[0]))
            if not batch:
                break
            hws = [HW[str(keys[i])] for i, w, pos in batch]
            o_, BOX = refine([A[i] for i, w, pos in batch], np.stack([C.lb_to_orig(anc[w], hw) for (i, w, pos), hw in zip(batch, hws)]))
            for n, (i, w, pos) in enumerate(batch):
                hw = hws[n]
                fb = np.stack([C.orig_to_lb(BOX[n, q], hw) for q in range(3)]).astype(np.float32)
                box = fb[o_["fam"][n]]
                alive[i][pos] = False
                ai = anchor_iou(anc[rows[i]], box); cy = (anc[rows[i], 0] + anc[rows[i], 2]) / 2; cx = (anc[rows[i], 1] + anc[rows[i], 3]) / 2
                inside = (cy >= box[0]) & (cy <= box[2]) & (cx >= box[1]) & (cx <= box[3])
                alive[i] &= ~((ai >= 0.3) | inside)
                meta.append((i, rnd, w))
                for k_, v in o_.items():
                    acc.setdefault(k_, []).append(v[n:n + 1])
                acc.setdefault("fit_box", []).append(fb[None])
        del A
    mi = np.array(meta, np.int64).reshape(-1, 3)
    res.update({f"d{d}_{k}": np.concatenate(v) for k, v in acc.items()})
    w = mi[:, 2]
    res.update({f"d{d}_img": mi[:, 0].astype(np.int32), f"d{d}_round": mi[:, 1].astype(np.int16), f"d{d}_win": w.astype(np.int32),
                f"d{d}_anchor": anc[w], f"d{d}_o": o[w], f"d{d}_lq": lq[w], f"d{d}_pi": pi[w], f"d{d}_s": s_all[w],
                f"d{d}_mult": src[f"d{d}_mult"][w], f"d{d}_kij": src[f"d{d}_kij"][w]})
    print(f"draw {d}: {len(mi)} refinements on {len(imgs)} images ({len(mi)/len(imgs):.2f}/image), {time.time()-t0:.0f}s", flush=True)
np.savez(os.path.join(OUTK, f"greedy_{SET}_s{STEPS}{'_quick' if quick else ''}.npz"), keys=keys, floor=FLOOR, rounds=ROUNDS, steps=STEPS, recrop=RECROP, tmpl=TFILE, **res)
print("done", f"{time.time()-t0:.0f}s", flush=True)
