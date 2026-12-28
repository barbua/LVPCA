"""Aligned RGB patches of greedy-detector candidates, cut from the ORIGINAL images at the chosen family's fitted box.

Usage: python tmpl30_patches.py SPLIT SET MODE [--size 64] [--margin 1.25]
For each candidate in tmpl30/k{k}/greedy_{SET}_{MODE}.npz, the fitted box (letterbox frame) is mapped to the original
image; a square-pixel patch covering margin x the box (each axis) is resampled to SIZE x SIZE (Lanczos when shrinking,
bicubic when enlarging; edges replicated). CPU only. Writes tmpl30/k{k}/greedy_{SET}_{MODE}_rgb.npz with d{d}_rgb (n, S, S, 3) uint8.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C

a = sys.argv; split, SET, MODE = int(a[1]), a[2], a[3]
SIZE = int(a[a.index("--size") + 1]) if "--size" in a else 64
MARGIN = float(a[a.index("--margin") + 1]) if "--margin" in a else 1.25
KD = os.path.join(HERE, C.ROOT, f"k{split}")
z = np.load(os.path.join(KD, f"greedy_{SET}_{MODE}.npz")); keys = z["keys"]; HW = C.image_sizes()


def patch(A, ob):
    H, W = A.shape[:2]
    cy, cx = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
    h, w = max(ob[2] - ob[0], 1.0) * MARGIN, max(ob[3] - ob[1], 1.0) * MARGIN
    y0, x0 = cy - h / 2, cx - w / 2
    yi0, xi0 = int(np.floor(y0)) - 2, int(np.floor(x0)) - 2; yi1, xi1 = int(np.ceil(y0 + h)) + 2, int(np.ceil(x0 + w)) + 2
    ys = np.clip(np.arange(yi0, yi1), 0, H - 1); xs = np.clip(np.arange(xi0, xi1), 0, W - 1)
    reg = Image.fromarray(A[ys][:, xs])
    method = Image.LANCZOS if max(h, w) > SIZE else Image.BICUBIC
    return np.asarray(reg.resize((SIZE, SIZE), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + w, y0 - yi0 + h)))


out = {}; t0 = time.time()
for d in sorted({int(k.split("_")[0][1:]) for k in z.files if k.endswith("_round")}):
    img = z[f"d{d}_img"]; box = z[f"d{d}_fit_box"][np.arange(len(img)), z[f"d{d}_fam"]]
    res = np.zeros((len(img), SIZE, SIZE, 3), np.uint8)

    def work(i):
        A = np.asarray(C.load_image(str(keys[i]))); idx = np.nonzero(img == i)[0]; hw = HW[str(keys[i])]
        return idx, [patch(A, C.lb_to_orig(box[j], hw)) for j in idx]
    with ThreadPoolExecutor(16) as ex:
        for idx, ps in ex.map(work, np.unique(img)):
            res[idx] = np.stack(ps)
    out[f"d{d}_rgb"] = res
    print(f"draw {d}: {len(img)} patches {time.time()-t0:.0f}s", flush=True)
np.savez(os.path.join(KD, f"greedy_{SET}_{MODE}_rgb.npz"), size=SIZE, margin=MARGIN, **out)
print("done", f"{time.time()-t0:.0f}s", flush=True)
