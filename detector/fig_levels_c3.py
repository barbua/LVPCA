"""Figure fig_levels.png: what a receiver can rebuild from the data sent at each level of on-sensor processing.

Two test frames of partition 0 (a: a white rectangular sign, whose record rebuilds it faithfully; b: a round sign,
whose rebuilt digits blur toward a common value while the record's class stays correct) (YOLOv8s template detector, held-out threshold tau_s = 0.05; COCO YOLOv8s reader ycf2;
'full' fusion re-fitted on held-out candidates as in native_bytes.py). Canvas = the 960x1280 letterboxed frame; gray where
nothing is sent.
  L1: the 40x40 RGB patch in the fitted box of every refinement, pasted back into its box (bilinear).
  L2: the same patch for every detection (score >= 0.01 after NMS), with its class.
  L3: the 51-byte record: the patch rebuilt from its 20 fp16 coefficients of the per-family pixel PCA (fitted on the
      partition-0 training patches in recon_codes_c3.npz, as in fig_recon_p4.py), pasted into the box, with its class.
Bytes per frame: 4,809 per refinement (L1), 4,811 per detection (L2), 51 per detection (L3).
Usage: python fig_levels.py  (writes fig_levels.png in the working directory; gpu env)
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, re, numpy as np, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_bytes_c3 as B
C = B.C
PY = RP.DETECTOR; LB = os.path.join(RP.IMAGES, "val")
KEYS = ["nOScD-sVfY4SHyESEGzB4A", "228aRNnCNX7G6CzyiBWhbw"]; SPLIT, TAU = 0, 0.05; GRAY = 128

Z = np.load(os.path.join(PY, "recon_codes_c3.npz"))
Ptr = Z["train_patches"].reshape(len(Z["train_codes"]), -1) / 255.; Ftr = Z["train_fam"]; PCA = {}
for f in range(3):
    Y = Ptr[Ftr == f]; mu = Y.mean(0); PCA[f] = (mu, np.linalg.svd(Y - mu, full_matrices=False)[2][:20])


def short(c):
    m = re.search(r"(\d+)", C.CLASSES[int(c)]); return m.group(1) if m else C.CLASSES[int(c)]


def cut40(A, b):
    y0, x0, y1, x1 = [float(v) for v in b]; H, W = A.shape[:2]
    p = int(np.ceil(max(0, -y0, -x0, y1 - H, x1 - W))) + 2
    Ap = np.pad(A, ((p, p), (p, p), (0, 0)), mode="edge")
    return np.asarray(Image.fromarray(Ap).resize((40, 40), Image.BILINEAR, box=(x0 + p, y0 + p, x1 + p, y1 + p)))


def paste(canvas, P, b):
    y0, x0, y1, x1 = [float(v) for v in b]; H, W = canvas.shape[:2]
    xi0, yi0 = int(round(max(x0, 0))), int(round(max(y0, 0))); xi1, yi1 = int(round(min(x1, W))), int(round(min(y1, H)))
    if xi1 <= xi0 or yi1 <= yi0:
        return
    big = np.asarray(Image.fromarray(P).resize((max(int(round(x1 - x0)), 1), max(int(round(y1 - y0)), 1)), Image.BILINEAR))
    ox, oy = xi0 - int(round(x0)), yi0 - int(round(y0)); sub = big[oy:oy + yi1 - yi0, ox:ox + xi1 - xi0]
    canvas[yi0:yi0 + sub.shape[0], xi0:xi0 + sub.shape[1]] = sub


def recon(P, f):
    mu, V = PCA[int(f)]; c = ((P.reshape(-1) / 255. - mu) @ V.T).astype(np.float16)
    return (np.clip(mu + c.astype(np.float64) @ V, 0, 1).reshape(40, 40, 3) * 255).round().astype(np.uint8)


def frames():
    S = B.setup(SPLIT); e = S["Tst"][0]; kt = B.prefix_mask(e, TAU); dets, idx = B.detections(S["m"], e, kt)
    keys = [str(k) for k in e["keys"]]; out = []
    for key in KEYS:
        i = keys.index(key); A = np.asarray(Image.open(os.path.join(LB, key + ".jpg")).convert("RGB"))
        L1, L2, L3 = (np.full_like(A, GRAY) for _ in range(3)); ref = np.nonzero(kt & (e["img"] == i))[0]
        for j in ref:
            paste(L1, cut40(A, e["box"][j]), e["box"][j])
        lab = []
        for j, cl in zip(idx[i], dets[i]["classes"].numpy()):
            b = e["box"][j]; P = cut40(A, b); paste(L2, P, b); paste(L3, recon(P, e["fam"][j]), b); lab.append((b, short(cl)))
        g = np.array(B.TG["val"][key]["gt"], float).reshape(-1, 5)
        out.append(dict(key=key, imgs=[A, L1, L2, L3], nref=len(ref), ndet=len(idx[i]), lab=lab, gt=g))
    return out


def zoom_region(g, H=960, W=1280, minw=300):
    y0, x0, y1, x1 = g[:, 0].min(), g[:, 1].min(), g[:, 2].max(), g[:, 3].max()
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2; w = max(minw, 1.6 * (x1 - x0), 1.6 * (y1 - y0) * 4 / 3); h = w * 3 / 4
    cx = min(max(cx, w / 2), W - w / 2); cy = min(max(cy, h / 2), H - h / 2)
    return cx - w / 2, cy - h / 2, w, h


def kb(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else (f"{n / 1e3:.1f} kB" if n >= 1e3 else f"{n:.0f} B")


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    ex = frames()
    fig = plt.figure(figsize=(6.85, 5.45))
    gs = fig.add_gridspec(4, 4, left=0.035, right=0.995, top=0.955, bottom=0.01, hspace=0.16, wspace=0.04)
    heads = ["Frame, 960\u00d71280 RGB", "L1: refinement patches", "L2: detection patches", "L3: 51-byte records"]
    for r, o in enumerate(ex):
        zx, zy, zw, zh = zoom_region(o["gt"][:1, :4])
        sizes = [960 * 1280 * 3, o["nref"] * 4809, o["ndet"] * 4811, o["ndet"] * 51]
        pl = lambda n, w: f"{n} {w}" + ("" if n == 1 else "s")
        notes = ["raw", pl(o["nref"], "patch").replace("patchs", "patches"), pl(o["ndet"], "detection"), pl(o["ndet"], "record")]
        for c in range(4):
            af = fig.add_subplot(gs[2 * r, c]); az = fig.add_subplot(gs[2 * r + 1, c])
            for a in (af, az):
                a.imshow(o["imgs"][c], interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
                for s in a.spines.values():
                    s.set_linewidth(0.5); s.set_color("0.3")
            af.add_patch(Rectangle((zx, zy), zw, zh, fill=False, lw=0.8, ec="#ffd000"))
            az.set_xlim(zx, zx + zw); az.set_ylim(zy + zh, zy)
            for s in az.spines.values():
                s.set_color("#ffd000"); s.set_linewidth(1.0)
            for (xa, ya), (xb, yb) in (((zx, zy + zh), (zx, zy)), ((zx + zw, zy + zh), (zx + zw, zy))):
                fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), "data", "data", axesA=af, axesB=az, color="#ffd000", lw=0.6))
            if r == 0:
                af.set_title(heads[c], fontsize=8, pad=3)
            af.text(0.025, 0.955, f"{notes[c]}: {kb(sizes[c])}", transform=af.transAxes, fontsize=6, color="white", ha="left", va="top",
                    bbox=dict(boxstyle="square,pad=0.2", fc="0.1", ec="none", alpha=0.85))
            if c >= 2:
                for b, t in o["lab"]:
                    y0, x0, y1, x1 = b
                    if x1 > zx and x0 < zx + zw and y1 > zy and y0 < zy + zh:
                        az.text((x0 + x1) / 2, y0 - 0.02 * zh, t, ha="center", va="bottom", fontsize=6, color="white",
                                bbox=dict(boxstyle="square,pad=0.15", fc="0.15", ec="none"))
        fig.text(0.008, gs[2 * r, 0].get_position(fig).y1, "ab"[r], fontsize=10, weight="bold", va="top")
    fig.savefig(os.path.join(PY, "paper_results_c3", "fig_levels.png"), dpi=300)
    for o in ex:
        print(o["key"], "refinements", o["nref"], "detections", o["ndet"], "classes", [t for _, t in o["lab"]],
              "GT", [short(c) for c in o["gt"][:, 4]])


if __name__ == "__main__":
    main()
