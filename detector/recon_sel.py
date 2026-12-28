"""Selection of test refinements for the reconstruction analysis (partition 0): for every test sign, the refinement of the
greedy run (greedy_test_all.npz, draw 0) whose chosen family is the sign's family and whose fitted box has the highest
IoU >= 0.5 with the annotation; sorted by that IoU (descending). Usage: python recon_sel.py GREEDY_NPZ OUT_JSON"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import sys, json, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tmpl30_common as C
from torchvision.ops import box_iou
z = np.load(sys.argv[1]); TV = json.load(open(C.MC + "/det_targets_allsl.json"))["val"]
img, fam, fb, win, keys = z["d0_img"], z["d0_fam"], z["d0_fit_box"], z["d0_anchor"], z["keys"]
out = []
for i, key in enumerate(keys):
    idx = np.nonzero(img == i)[0]
    for g in TV[str(key)]["gt"]:
        gf = int(C.FAMILY[int(g[4])]); c = idx[fam[idx] == gf]
        if not len(c):
            continue
        iou = box_iou(torch.as_tensor(fb[c, gf], dtype=torch.float64), torch.as_tensor([g[:4]], dtype=torch.float64))[:, 0].numpy()
        j = int(np.argmax(iou))
        if iou[j] >= 0.5:
            out.append(dict(n=int(c[j]), key=str(key), gcls=int(g[4]), gfam=gf, iou_fit=float(iou[j]), win=[float(x) for x in win[c[j]]]))
out.sort(key=lambda d: -d["iou_fit"]); json.dump(out, open(sys.argv[2], "w")); print(len(out), "signs")
