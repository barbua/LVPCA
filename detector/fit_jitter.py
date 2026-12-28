"""Fit the placement-jitter distribution of the template training crops to the proposal windows.

Usage: TMPL30_VER=_p2 python fit_jitter.py [--split 0]
Windows: for every annotated sign of the training images of partition SPLIT, the window with the highest pi among the
300 highest-pi windows of its image ({C.PROPS}/sp{k}_train_all.npz) that has IoU >= 0.3 with it (the window the
greedy detector refines first for that sign; later overlapping windows are suppressed). Per window, relative to that sign (letterbox frame): center offset dx, dy in sign widths
/ heights, log size ds = log(sqrt(w h)_window / sqrt(w h)_sign), log aspect da = log((w/h)_window / (w/h)_sign).
Fit: mean and s.d. of each; clipping at the 1st / 99th percentiles (symmetric for dx, dy, da).
Writes {C.JITDIR}/jitter_params.json (format read by tmpl30_jitcrops.py) and prints the median IoU of these windows.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmpl30_common as C
a = sys.argv; split = int(a[a.index("--split") + 1]) if "--split" in a else 0
z = np.load(os.path.join(C.PROPS, f"sp{split}_train_all.npz")); keys = z["keys"]; img = z["d0_img"]; anc = z["d0_anchor"].astype(np.float64)
TG = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))["train"]
rows = []
for i in np.unique(img):
    gt = np.array([b[:4] for b in TG[str(keys[i])]["gt"]], np.float64).reshape(-1, 4)
    if not len(gt):
        continue
    A = anc[img == i]
    y0 = np.maximum(A[:, None, 0], gt[None, :, 0]); x0 = np.maximum(A[:, None, 1], gt[None, :, 1])
    y1 = np.minimum(A[:, None, 2], gt[None, :, 2]); x1 = np.minimum(A[:, None, 3], gt[None, :, 3])
    inter = np.clip(y1 - y0, 0, None) * np.clip(x1 - x0, 0, None)
    ar = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    iou = inter / (ar(A)[:, None] + ar(gt)[None, :] - inter)
    PI = z["d0_pi"][img == i]
    for g_i, g in enumerate(gt):
        ok = np.nonzero(iou[:, g_i] >= 0.3)[0]
        if not len(ok):
            continue
        w = A[ok[np.argmax(PI[ok])]]; u = iou[ok[np.argmax(PI[ok])], g_i]
        gw, gh, ww, wh = g[3] - g[1], g[2] - g[0], w[3] - w[1], w[2] - w[0]
        rows.append([((w[1] + w[3]) - (g[1] + g[3])) / 2 / gw, ((w[0] + w[2]) - (g[0] + g[2])) / 2 / gh,
                     np.log(np.sqrt(ww * wh) / np.sqrt(gw * gh)), np.log((ww / wh) / (gw / gh)), u])
R = np.array(rows)
sym = lambda v: float(max(abs(np.percentile(v, 1)), abs(np.percentile(v, 99))))
P = dict(dx=[float(R[:, 0].mean()), float(R[:, 0].std()), sym(R[:, 0])], dy=[float(R[:, 1].mean()), float(R[:, 1].std()), sym(R[:, 1])],
         ds=[float(R[:, 2].mean()), float(R[:, 2].std()), float(np.percentile(R[:, 2], 1)), float(np.percentile(R[:, 2], 99))],
         da=[float(R[:, 3].mean()), float(R[:, 3].std()), sym(R[:, 3])], n_windows=int(len(R)), median_iou=float(np.median(R[:, 4])), split=split)
JO = os.environ.get("JIT_OUT", C.JITDIR); os.makedirs(JO, exist_ok=True); json.dump(P, open(os.path.join(JO, "jitter_params.json"), "w"), indent=1)
print(json.dumps(P))
