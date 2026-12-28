"""Ablation without the self-aligning template: proposal network + reader only (p3 proposals, 300 windows per image).

Usage: python notmpl.py SPLIT [SETS]      (SETS default heldout,test,train; gpu env; outputs under ./notmpl/k{k}/)
Greedy loop exactly as tmpl30_greedy.py but with no fit: per image, take the unsuppressed window with the highest pi,
stop if its sign probability s = sigmoid(o) q < 0.005 (floor; tau_s is applied later as a prefix rule) or after 15
rounds; the box is the window itself; suppress every remaining window whose center lies inside it or whose IoU with it
is >= 0.3. Writes greedy_{set}_all.npz with the same fields as the template detector (fit_box = the window for all
three families, fam = 0, no fit-quality fields) and greedy_{set}_all_rgb.npz: the 64x64 RGB patch at 1.25x the window,
cut from the original image exactly as tmpl30_patches.py does.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_common as N
C = N.C
PY = os.path.dirname(os.path.abspath(__file__)); PROPS = os.path.join(PY, "props_c")
OUT = os.path.join(os.getcwd(), "notmpl"); FLOOR, ROUNDS = 0.005, 15


def iou(anc, box):
    y0 = np.maximum(anc[:, 0], box[0]); x0 = np.maximum(anc[:, 1], box[1]); y1 = np.minimum(anc[:, 2], box[2]); x1 = np.minimum(anc[:, 3], box[3])
    inter = np.clip(y1 - y0, 0, None) * np.clip(x1 - x0, 0, None); ar = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (ar(anc) + ar(box) - inter)


def greedy(split, set_):
    src = np.load(os.path.join(PROPS, f"sp{split}_{set_}_all.npz")); keys = src["keys"]; res = {}
    for d in sorted({int(k.split("_")[0][1:]) for k in src.files if k.endswith("_img")}):
        img = src[f"d{d}_img"]; anc = src[f"d{d}_anchor"]; o = src[f"d{d}_o"]; lq = src[f"d{d}_lq"]
        s_all = 1 / (1 + np.exp(-o)) * np.exp(lq); meta = []
        for i in np.unique(img):
            rows = np.nonzero(img == i)[0]; alive = np.ones(len(rows), bool)      # rows already sorted by pi per image
            for rnd in range(ROUNDS):
                cand = np.nonzero(alive)[0]
                if not len(cand) or s_all[rows[cand[0]]] < FLOOR:
                    break
                w = rows[cand[0]]; box = anc[w]; alive[cand[0]] = False
                cy = (anc[rows, 0] + anc[rows, 2]) / 2; cx = (anc[rows, 1] + anc[rows, 3]) / 2
                inside = (cy >= box[0]) & (cy <= box[2]) & (cx >= box[1]) & (cx <= box[3])
                alive &= ~((iou(anc[rows], box) >= 0.3) | inside); meta.append((i, rnd, w))
        mi = np.array(meta, np.int64).reshape(-1, 3); w = mi[:, 2]; n = len(w)
        res.update({f"d{d}_img": mi[:, 0].astype(np.int32), f"d{d}_round": mi[:, 1].astype(np.int16), f"d{d}_win": w.astype(np.int32),
                    f"d{d}_anchor": anc[w], f"d{d}_o": o[w], f"d{d}_lq": lq[w], f"d{d}_pi": src[f"d{d}_pi"][w], f"d{d}_s": s_all[w],
                    f"d{d}_mult": src[f"d{d}_mult"][w], f"d{d}_kij": src[f"d{d}_kij"][w],
                    f"d{d}_fit_box": np.repeat(anc[w][:, None], 3, 1).astype(np.float32), f"d{d}_fam": np.zeros(n, np.int64)})
        print(f"split {split} {set_} draw {d}: {n} windows on {len(np.unique(img))} images ({n / len(np.unique(img)):.2f}/image)", flush=True)
    np.savez(os.path.join(OUT, f"k{split}", f"greedy_{set_}_all.npz"), keys=keys, floor=FLOOR, rounds=ROUNDS, **res)
    return res, keys


def patches(split, set_, res, keys, size=64, margin=1.25):
    out = {}; t0 = time.time()
    for d in sorted({int(k.split("_")[0][1:]) for k in res if k.endswith("_round")}):
        img = res[f"d{d}_img"]; box = res[f"d{d}_anchor"]; arr = np.zeros((len(img), size, size, 3), np.uint8)
        def work(i):
            A = np.asarray(C.load_image(str(keys[i]))); idx = np.nonzero(img == i)[0]; hw = N.HW[str(keys[i])]
            return idx, [N.patch(A, C.lb_to_orig(box[j], hw), size, margin) for j in idx]
        with ThreadPoolExecutor(16) as ex:
            for idx, ps in ex.map(work, np.unique(img)):
                arr[idx] = np.stack(ps)
        out[f"d{d}_rgb"] = arr
    np.savez(os.path.join(OUT, f"k{split}", f"greedy_{set_}_all_rgb.npz"), size=size, margin=margin, **out)
    print(f"split {split} {set_}: patches {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    split = int(sys.argv[1]); sets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["heldout", "test", "train"]
    os.makedirs(os.path.join(OUT, f"k{split}"), exist_ok=True)
    for s in sets:
        if not os.path.exists(os.path.join(OUT, f"k{split}", f"greedy_{s}_all_rgb.npz")):
            r, k = greedy(split, s); patches(split, s, r, k)
