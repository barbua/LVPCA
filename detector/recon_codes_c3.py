"""Transmitted appearance codes and aligned RGB patches, partition 0 (YOLOv8s-feature family templates, jittered crops).

Training signs (MC partition-0 train images, shared gt crops): code = 20 PCA coefficients of the normalized feature
sample at the annotation box, with the template of the sign's family. Test signs: one refined detection per sign
(recon_sel.json: the correct-family refinement with the highest IoU >= 0.5 from the ranked greedy run); the window is
re-refined with the same Refiner (20 steps, crop 0) and the code is taken at the final pose of the lowest-energy
family, exactly what the sensor would transmit. Patches: 40x40 RGB inside the box, bilinear, from the same crop.
Writes recon_codes.npz.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
os.environ.setdefault("TMPL30_VER","_c3"); os.environ.setdefault("PROP_RUNS","props_runs_coco")
import numpy as np, torch, torch.nn.functional as F, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ["TMPL30_FEAT"] = "yolo"; os.environ.pop("TMPL30_TAG", None)
import tmpl30_common as C
from tmpl30_fit import Refiner, load_fits
from tmpl30_yolo import make_front

dev = "cuda"; S = 40
ck = torch.load(os.path.join(HERE, "tmpl30_yolo_c3", "k0", "templates_jit.pt"), weights_only=False)
fe = make_front(0, dev); FITS = load_fits(ck, dev)
R = Refiner(fe, ck["chan_mean"].to(dev), ck["chan_W"].to(dev), FITS, steps=3, recrop=0, dev=dev)


def patches(crops, pose):
    """crops (B,160,160,3) uint8, pose (B,4) [cx,cy,log w,log h] crop px -> (B,S,S,3) uint8."""
    I = torch.from_numpy(np.stack(crops)).to(dev).permute(0, 3, 1, 2).float()
    cx, cy, w, h = pose[:, 0], pose[:, 1], pose[:, 2].exp(), pose[:, 3].exp(); W = I.shape[-1]
    th = torch.zeros(len(I), 2, 3, device=dev)
    th[:, 0, 0] = w / W; th[:, 1, 1] = h / W; th[:, 0, 2] = 2 * cx / W - 1; th[:, 1, 2] = 2 * cy / W - 1
    g = F.affine_grid(th, (len(I), 3, S, S), align_corners=False)
    return F.grid_sample(I, g, mode="bilinear", align_corners=False).clamp(0, 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def codes(Fm, pose, fam):
    out = torch.zeros(len(Fm), 20, device=dev)
    for q, fit in enumerate(FITS):
        m = fam == q
        if m.any():
            N = fit.space.normalize(fit.space.sample(Fm[m], pose[m])); out[m] = fit.app.encode(N)
    return out.cpu().numpy()


# ---- training signs of partition 0
tr = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_train.npz"))
k_tr = set(pd.read_csv(os.path.join(C.MC, "splits", "allsl_seed0", "train.csv")).key)
idx = np.array([i for i, k in enumerate(tr["key"]) if k in k_tr])
TC, TP = [], []
for c0 in range(0, len(idx), 128):
    ii = idx[c0:c0 + 128]; crops = list(tr["images"][ii])
    Fm = R.features(crops); b = torch.as_tensor(tr["box"][ii], device=dev)
    pose = torch.stack([b[:, 0], b[:, 1], b[:, 2].log(), b[:, 3].log()], 1)
    TC.append(codes(Fm, pose, torch.as_tensor(tr["fam"][ii], device=dev))); TP.append(patches(crops, pose))
TC, TP = np.concatenate(TC), np.concatenate(TP)
print("train", TC.shape, TP.shape, flush=True)

# ---- test detections
sel = json.load(open(os.path.join(HERE, "recon_sel_c3.json"))); HW = C.image_sizes()
XC, XP, XF, XI = [], [], [], []
for c0 in range(0, len(sel), 32):
    ch = sel[c0:c0 + 32]
    ims = [np.asarray(C.load_image(s["key"])) for s in ch]
    bo = np.stack([C.lb_to_orig(np.array(s["win"]), HW[s["key"]]) for s in ch])
    o = R(ims, bo)
    fam = torch.as_tensor(o["fam"], device=dev).long()
    pose = o["pose0"][torch.arange(len(ch), device=dev), fam]
    crops = [C.context_crop(ims[n], bo[n])[0] for n in range(len(ch))]
    XC.append(codes(o["Fm0"], pose, fam)); XP.append(patches(crops, pose)); XF.append(o["fam"])
XC, XP, XF = np.concatenate(XC), np.concatenate(XP), np.concatenate(XF)
np.savez(os.path.join(HERE, "recon_codes_c3.npz"), train_codes=TC, train_patches=TP, train_fam=tr["fam"][idx], train_cls=tr["cls"][idx],
         test_codes=XC, test_patches=XP, test_fam=XF, test_gfam=np.array([s["gfam"] for s in sel]), test_cls=np.array([s["gcls"] for s in sel]),
         test_key=np.array([s["key"] for s in sel]), test_iou=np.array([s["iou_fit"] for s in sel]))
print("test", XC.shape, "family agreement", float((XF == np.array([s["gfam"] for s in sel])).mean()), flush=True)
