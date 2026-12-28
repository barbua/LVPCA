"""Context crops of every clean ground-truth sign of the 30 classes (MC train pool and MTSD-val test).

Writes tmpl30/gt_crops_{train,val}.npz: images (N,160,160,3) uint8, box (N,4) [cx,cy,w,h] crop px, scale f,
origin (N,2), key, cls, fam, lb_box (N,4) [y0,x0,y1,x1] letterbox, orig_box (N,4) original px.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmpl30_common as C

OUT = os.path.abspath(C.GTDIR); os.makedirs(OUT, exist_ok=True)
TG = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))
HW = C.image_sizes()


def work(args):
    key, gts = args
    A = np.asarray(C.load_image(key))
    hw = HW[key]
    assert A.shape[:2] == tuple(hw), (key, A.shape, hw)
    out = []
    for g in gts:
        ob = C.lb_to_orig(np.array(g[:4]), hw)
        crop, box, f, org = C.context_crop(A, ob)
        out.append((key, int(g[4]), crop, box, f, org, np.array(g[:4], np.float32), ob.astype(np.float32)))
    return out


for s in ("val", "train"):
    t0 = time.time()
    items = [(k, e["gt"]) for k, e in TG[s].items() if len(e["gt"])]
    rows = []
    with ThreadPoolExecutor(16) as ex:
        for r in ex.map(work, items):
            rows += r
    np.savez(os.path.join(OUT, f"gt_crops_{s}.npz"),
             images=np.stack([r[2] for r in rows]), box=np.stack([r[3] for r in rows]), scale=np.array([r[4] for r in rows]),
             origin=np.array([r[5] for r in rows]), key=np.array([r[0] for r in rows]), cls=np.array([r[1] for r in rows]),
             fam=C.FAMILY[np.array([r[1] for r in rows])], lb_box=np.stack([r[6] for r in rows]), orig_box=np.stack([r[7] for r in rows]))
    print(s, len(rows), "signs from", len(items), "images", f"{time.time()-t0:.0f}s", flush=True)
