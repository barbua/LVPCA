"""Capture of the family templates from MC proposal anchors, with re-cropping (tmpl30_fit.Refiner).

Usage: python tmpl30_capture2.py SPLIT [MODE] [--recrop 0,1,2] [--steps 20] [--tmpl templates_anchor.pt]
For every test GT sign the sampled window (draw 0) with the highest IoU with it is the start, as in tmpl30_capture.py.
For each recrop value R, all three family templates are fitted (20 steps in the anchor crop, then R re-crops around
the current fit, 20 steps each). Writes {ROOT}/k{k}/capture2_{MODE}_{tmpl}.csv (one row per sign and R) and prints a summary.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
from tmpl30_fit import Refiner, load_fits
from tmpl30_yolo import make_front

dev = "cuda"; a = sys.argv; split = int(a[1]); MODE = a[2] if len(a) > 2 and not a[2].startswith("--") else "N128"
RS = [int(x) for x in a[a.index("--recrop") + 1].split(",")] if "--recrop" in a else [0, 1, 2]
STEPS = int(a[a.index("--steps") + 1]) if "--steps" in a else 20
TFILE = a[a.index("--tmpl") + 1] if "--tmpl" in a else "templates_anchor.pt"
KD = os.path.join(HERE, C.ROOT, f"k{split}")
src = np.load(os.path.join(HERE, C.PROPS, f"sp{split}_test_{MODE}.npz")); keys = src["keys"]
img, anc = src["d0_img"], src["d0_anchor"]
TV = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))["val"]; HW = C.image_sizes()
ck = torch.load(os.path.join(KD, TFILE), weights_only=False)
fe = make_front(split, dev); FITS = load_fits(ck, dev)


def iou1(a, b):
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0); ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return inter / (ar(a) + ar(b) - inter)


starts = []
for i, k in enumerate(keys):
    g = np.array(TV[str(k)]["gt"], float).reshape(-1, 5); m = np.nonzero(img == i)[0]
    for gg in g:
        if len(m):
            j = int(np.argmax([iou1(anc[w], gg[:4]) for w in m])); starts.append((i, gg, m[j]))
rows = []
for R in RS:
    ref = Refiner(fe, ck["chan_mean"].to(dev), ck["chan_W"].to(dev), FITS, steps=STEPS, recrop=R, dev=dev)
    for c0 in range(0, len(starts), 64):
        chunk = starts[c0:c0 + 64]
        ims = [np.asarray(C.load_image(str(keys[i]))) for i, _, _ in chunk]
        hws = [HW[str(keys[i])] for i, _, _ in chunk]
        o = ref(ims, np.stack([C.lb_to_orig(anc[w], hw) for (i, gg, w), hw in zip(chunk, hws)]))
        for n, (i, gg, w) in enumerate(chunk):
            gf = int(C.FAMILY[int(gg[4])]); bf = int(o["fam"][n]); lb = lambda q: C.orig_to_lb(o["box"][n, q], hws[n])
            rows.append(dict(recrop=R, img=i, cls=int(gg[4]), family=gf, size=float(np.sqrt((gg[2] - gg[0]) * (gg[3] - gg[1]))),
                             iou_anchor=iou1(anc[w], gg[:4]), iou_own=iou1(lb(gf), gg[:4]), iou_best=iou1(lb(bf), gg[:4]), best_family=bf))
D = pd.DataFrame(rows); D.to_csv(os.path.join(KD, f"capture2_{MODE}_{TFILE[:-3]}.csv"), index=False)
for R, g in D.groupby("recrop"):
    print(f"recrop {R}: n={len(g)} best-energy family IoU median {g.iou_best.median():.3f} >=0.5 {(g.iou_best>=0.5).mean():.3f} "
          f">=0.8 {(g.iou_best>=0.8).mean():.3f} | own family >=0.8 {(g.iou_own>=0.8).mean():.3f} | family correct {(g.best_family==g.family).mean():.3f}", flush=True)
