"""Placement-jittered context crops of every ground-truth sign (same signs and order as tmpl30/gt_crops_{set}.npz).

Template training crops placed and zoomed from the annotation box always show the sign centered at TARGET px, which
lets a pose regressor learn the crop frame instead of the image (it then fails on crops placed from proposal anchors).
Here each sign gets J crops placed and zoomed from a randomly displaced box ("placement"), drawn to match the MC
proposal anchors that overlap a sign (IoU >= 0.3, split 0 train, N128): center offset dx, dy ~ N(0, 0.16) box widths /
heights (clipped +-0.35), log size ds ~ N(0.08, 0.20) (clipped [-0.45, 0.6]), log aspect da ~ N(0, 0.18) (clipped +-0.45).

Usage: python tmpl30_jitcrops.py [--J 3] [--sets train,val]   (CPU; seed 0 for train, 1 for val)
Writes tmpl30/jit_crops_{set}.npz: images (N,J,160,160,3) uint8; box (N,J,4) [cx,cy,w,h] annotation in crop px;
place (N,J,4) [cx,cy,w,h] placement box in crop px (the anchor-like start); scale (N,J); origin (N,J,2); key; jit (N,J,4).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmpl30_common as C

a = sys.argv
J = int(a[a.index("--J") + 1]) if "--J" in a else 3
SETS = a[a.index("--sets") + 1].split(",") if "--sets" in a else ["train", "val"]
OUT = os.path.abspath(C.GTDIR)                     # gt crops (independent of the proposals)
JOUT = os.path.abspath(C.JITDIR); os.makedirs(JOUT, exist_ok=True)
import json
JP = json.load(open(os.path.join(JOUT, "jitter_params.json"))) if os.path.exists(os.path.join(JOUT, "jitter_params.json")) else \
    dict(dx=[0, 0.16, 0.35], dy=[0, 0.16, 0.35], ds=[0.08, 0.20, -0.45, 0.6], da=[0, 0.18, 0.45])   # mean, sd, clip


def jitter(n, rng):
    dx = np.clip(rng.normal(JP["dx"][0], JP["dx"][1], n), -JP["dx"][2], JP["dx"][2]); dy = np.clip(rng.normal(JP["dy"][0], JP["dy"][1], n), -JP["dy"][2], JP["dy"][2])
    ds = np.clip(rng.normal(JP["ds"][0], JP["ds"][1], n), JP["ds"][2], JP["ds"][3]); da = np.clip(rng.normal(JP["da"][0], JP["da"][1], n), -JP["da"][2], JP["da"][2])
    return np.stack([dx, dy, ds, da], 1)


def placed(ob, j):
    """ob [y0,x0,y1,x1] original px, j = (dx, dy, ds, da) -> displaced box [y0,x0,y1,x1]."""
    w, h = ob[3] - ob[1], ob[2] - ob[0]; cx, cy = (ob[1] + ob[3]) / 2 + j[0] * w, (ob[0] + ob[2]) / 2 + j[1] * h
    s = np.sqrt(w * h) * np.exp(j[2]); r = np.sqrt(w / h) * np.exp(j[3] / 2)
    w2, h2 = s * r, s / r
    return np.array([cy - h2 / 2, cx - w2 / 2, cy + h2 / 2, cx + w2 / 2])


for s in SETS:
    t0 = time.time()
    g = np.load(os.path.join(OUT, f"gt_crops_{s}.npz")); keys, OB = g["key"], g["orig_box"].astype(np.float64)
    JIT = jitter(len(keys) * J, np.random.default_rng(0 if s == "train" else 1)).reshape(len(keys), J, 4)
    by = {}
    for n, k in enumerate(keys):
        by.setdefault(k, []).append(n)

    def work(k):
        A = np.asarray(C.load_image(str(k))); out = []
        for n in by[k]:
            for j in range(J):
                crop, pb, f, org = C.context_crop(A, placed(OB[n], JIT[n, j]))
                ob = OB[n]; box = np.array([((ob[1] + ob[3]) / 2 - org[0]) * f, ((ob[0] + ob[2]) / 2 - org[1]) * f,
                                            (ob[3] - ob[1]) * f, (ob[2] - ob[0]) * f], np.float32)
                out.append((n, j, crop, box, pb, f, org))
        return out

    images = np.zeros((len(keys), J, C.S, C.S, 3), np.uint8); box = np.zeros((len(keys), J, 4), np.float32)
    place = np.zeros((len(keys), J, 4), np.float32); scale = np.zeros((len(keys), J)); origin = np.zeros((len(keys), J, 2))
    with ThreadPoolExecutor(16) as ex:
        for r in ex.map(work, list(by)):
            for n, j, crop, b, pb, f, org in r:
                images[n, j], box[n, j], place[n, j], scale[n, j], origin[n, j] = crop, b, pb, f, org
    np.savez(os.path.join(JOUT, f"jit_crops_{s}.npz"), images=images, box=box, place=place, scale=scale, origin=origin, key=keys, jit=JIT.astype(np.float32))
    print(s, len(keys), "signs x", J, f"{time.time()-t0:.0f}s", flush=True)
