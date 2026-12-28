"""Capture of the family templates from MC proposal anchors (test signs of one split).

Usage: python tmpl30_capture.py SPLIT [MODE]   (default MODE N128, draw 0)
For every test GT sign, the sampled window with the highest IoU with it is the start; all three family templates are
run from its anchor for 50 steps (recorded at 0/10/20/50). Reports IoU with the annotation for the template of the
sign's own family and for the lowest-energy family, and how often the lowest-energy family is the sign's family.
Writes {ROOT}/k{k}/capture_{MODE}_{tmpl}.csv (one row per sign). --crop gt (diagnostic): crop placed and zoomed from the annotation box
instead of the anchor, start pose = the anchor box mapped into that crop (-> ..._gtcrop.csv).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
from tmpl30_space import Space
import feat_aam as FA
from aam_model import box_iou

dev = "cuda"; split = int(sys.argv[1]); MODE = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "N128"
KD = os.path.join(HERE, C.ROOT, f"k{split}")
src = np.load(os.path.join(HERE, C.PROPS, f"sp{split}_test_{MODE}.npz")); keys = src["keys"]
img, anc = src["d0_img"], src["d0_anchor"]
TV = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))["val"]; HW = C.image_sizes()
TFILE = sys.argv[sys.argv.index("--tmpl") + 1] if "--tmpl" in sys.argv else "templates_anchor.pt"
ck = torch.load(os.path.join(KD, TFILE), weights_only=False)
CROP = sys.argv[sys.argv.index("--crop") + 1] if "--crop" in sys.argv else "anchor"   # anchor | gt (diagnostic)
MU, W = ck["chan_mean"].to(dev), ck["chan_W"].to(dev); FITS = []
for fname in C.FAMILIES:
    f = ck["families"][fname]; space = Space(f["mask"]).to(dev)
    pca = FA.PCAAppearance(torch.randn(f["pca"]["ev"].shape[0], *f["pca_shape"], device=dev)); pca.load_state_dict(f["pca"]); pca.to(dev)
    fit = FA.FeatFitter(space, pca, "cnn").to(dev); fit.reg.load_state_dict(f["reg"]); fit.eval(); FITS.append(fit)
from tmpl30_yolo import make_front
fe = make_front(split, dev)


def iou1(a, b):
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0); ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return inter / (ar(a) + ar(b) - inter)


starts = []
for i, k in enumerate(keys):
    g = np.array(TV[str(k)]["gt"], float).reshape(-1, 5); m = np.nonzero(img == i)[0]
    for gg in g:
        if not len(m):
            starts.append((i, gg, None)); continue
        ious = [iou1(anc[w], gg[:4]) for w in m]; j = int(np.argmax(ious)); starts.append((i, gg, m[j]))
rows = []
for c0 in range(0, len(starts), 64):
    chunk = [s for s in starts[c0:c0 + 64] if s[2] is not None]
    crops, bcs, info = [], [], []
    for i, gg, w in chunk:
        hw = HW[str(keys[i])]; A = np.asarray(C.load_image(str(keys[i])))
        ab = C.lb_to_orig(anc[w], hw)
        if CROP == "gt":                       # diagnostic: crop placed/zoomed from the annotation, start pose = anchor in that crop
            crop, _, f, org = C.context_crop(A, C.lb_to_orig(gg[:4], hw))
            bc = np.array([((ab[1] + ab[3]) / 2 - org[0]) * f, ((ab[0] + ab[2]) / 2 - org[1]) * f, (ab[3] - ab[1]) * f, (ab[2] - ab[0]) * f], np.float32)
        else:
            crop, bc, f, org = C.context_crop(A, ab)
        crops.append(crop); bcs.append(bc); info.append((f, org, hw))
    with torch.no_grad():
        I = torch.from_numpy(np.stack(crops)).to(dev).permute(0, 3, 1, 2).float() / 255
        Fm = torch.cat([torch.einsum("bchw,kc->bkhw", fe(I[j:j + 32]).float() - MU[None, :, None, None], W) for j in range(0, len(I), 32)])
        b = torch.as_tensor(np.stack(bcs), device=dev); p0 = torch.stack([b[:, 0], b[:, 1], b[:, 2].log(), b[:, 3].log()], 1)
        P = {}; E = []
        for q, fit in enumerate(FITS):
            p = p0
            for t in range(1, 51):
                p, _ = fit.step(Fm, p)
                if t in (10, 20, 50):
                    P[(q, t)] = p.cpu().numpy()
            E.append(fit.residual(Fm, P[(q, 20)] if False else torch.as_tensor(P[(q, 20)], device=dev)).pow(2).mean((1, 2)).cpu().numpy())
    E = np.stack(E, 1)
    for n, (i, gg, w) in enumerate(chunk):
        f, org, hw = info[n]; gf = int(C.FAMILY[int(gg[4])]); bf = int(E[n].argmin())
        box = lambda q, t: C.orig_to_lb(C.crop_pose_to_orig(P[(q, t)][n], f, org), hw)
        rows.append(dict(img=i, cls=int(gg[4]), family=gf, size=float(np.sqrt((gg[2] - gg[0]) * (gg[3] - gg[1]))),
                         iou_anchor=iou1(anc[w], gg[:4]), **{f"iou_own_{t}": iou1(box(gf, t), gg[:4]) for t in (10, 20, 50)},
                         **{f"iou_best_{t}": iou1(box(bf, t), gg[:4]) for t in (10, 20, 50)}, best_family=bf))
D = pd.DataFrame(rows); D.to_csv(os.path.join(KD, f"capture_{MODE}_{TFILE[:-3]}" + ("_gtcrop" if CROP == "gt" else "") + ".csv"), index=False)
print(f"{len(starts)} test signs, {len(D)} with a sampled window in the image")
for nm, g in [("all", D)] + [(C.FAMILIES[f], D[D.family == f]) for f in range(3)]:
    print(f"{nm:6s} n={len(g):3d} IoU anchor {g.iou_anchor.median():.3f} (>=0.5: {(g.iou_anchor>=0.5).mean():.3f}) | own family @20 {g.iou_own_20.median():.3f} "
          f"succ0.5 {(g.iou_own_20>=0.5).mean():.3f} succ0.8 {(g.iou_own_20>=0.8).mean():.3f} @50 succ0.8 {(g.iou_own_50>=0.8).mean():.3f} | "
          f"best-energy family @20 succ0.5 {(g.iou_best_20>=0.5).mean():.3f} | family correct {(g.best_family==g.family).mean():.3f}")
