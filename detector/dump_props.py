"""Dump the windows of the proposal network (trunk + objectness + scale networks).

Usage: python dump_props.py SPLIT [--sets heldout,test,train] [--top 300] [--quick]
Mode 'all': the --top windows of all 96,000 ranked by pi, deterministic. PROP_RUNS: folder of the proposal networks (default props_runs_coco).
Per draw, flat arrays over the distinct windows of all images: img, kij (k,i,j), anchor (y0,x0,y1,x1; 960x1280
letterbox frame), o (objectness logit), lq (log q(k|i,j)), pi = p_T(i,j) q(k|i,j), mult (times drawn).
Writes props{TMPL30_VER}/sp{k}_{set}_{mode}.npz.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time
import numpy as np, torch

MC = RP.MC
DATA = RP.IMAGES
VER = os.environ.get("TMPL30_VER", "")
OUT = os.path.abspath("props" + VER); os.makedirs(OUT, exist_ok=True)
a = sys.argv; split = int(a[1]); quick = "--quick" in a
sets = a[a.index("--sets") + 1].split(",") if "--sets" in a else ["heldout", "test", "train"]
TOP = int(a[a.index("--top") + 1]) if "--top" in a else 300
os.chdir(MC); sys.path.insert(0, MC); os.environ.setdefault("YOLO_OFFLINE", "1")
from pyramid_det import PyramidDet, make_anchors, load_split, DENSE
from pyramid_ats import load_splits, load_ckpt

PR = os.path.join(RP.DETECTOR, os.environ.get("PROP_RUNS", "props_runs_coco"))
run = os.path.join(PR, f"sp{split}")
A = json.load(open(os.path.join(run, "history.json")))["args"]; sel = json.load(open(os.path.join(run, "selection.json")))
T = sel["T"]
TG = json.load(open("det_targets_allsl.json")); K = len(json.load(open("mtsd_allsl.json"))["meta"]["classes"])
tr, ho, te = load_splits("mtsd_allsl.json", A["splits"], A.get("labels"), data_root=DATA)
if quick:
    tr, ho, te = tr[::40], ho[::6], te[::8]
dev = "cuda"
m = PyramidDet(K, trunk=A["trunk"], sparse_patch=A["sparse_patch"], trunk_weights=A.get("trunk_weights")).to(dev)
load_ckpt(m, os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/"))), dev); m.eval()


@torch.no_grad()
def props(x):
    """Objectness logits (B,h,w) and log q (B,h,w,S) from the dense levels only (no window head)."""
    x = m.linear_transform(x); B, _, H, W = x.shape
    maps = m.level_maps(x, DENSE); fused = m.fused_grid(maps, H, W)
    return m.pos_head(fused)[:, 0], m.log_q_grid(fused), H, W


def run_set(items, folder, mode, seed, chunk=300, bt=4):
    torch.manual_seed(seed)
    rec = {k: [] for k in ("img", "kij", "anchor", "o", "lq", "pi", "mult")}
    n0 = 0
    for c0 in range(0, len(items), chunk):
        xs, _, _, _ = load_split(TG["train" if folder.endswith("train") else "val"], items[c0:c0 + chunk], folder)
        for b0 in range(0, len(xs), bt):
            x = torch.from_numpy(np.stack(xs[b0:b0 + bt])).permute(0, 3, 1, 2).to(dev).float() / 255.
            o, lq, H, W = props(x); B, h, w = o.shape; S = lq.shape[-1]
            anc = make_anchors(H, W, dev).reshape(S, h, w, 4)
            p = torch.softmax(o.reshape(B, -1) / T, -1).reshape(B, h, w)
            pi = p[..., None] * lq.exp()                                         # (B,h,w,S)
            if mode == "all":
                flat = pi.permute(0, 3, 1, 2).reshape(B, -1)                      # (B, S*h*w) in (k,i,j) order
                top = flat.topk(TOP, 1)
                kk, rem = top.indices // (h * w), top.indices % (h * w); ii, jj = rem // w, rem % w
                kij = torch.stack([kk, ii, jj], -1); mult = torch.ones_like(kk)
                kijs = [(kij[bb], mult[bb]) for bb in range(B)]
            else:
                draws = m.draw(o, lq, int(mode[1:]), floor=0.0, T=T)               # (B,N,3) (k,i,j)
                kijs = []
                for bb in range(B):
                    u, cnt = torch.unique(draws[bb], dim=0, return_counts=True); kijs.append((u, cnt))
            for bb, (kij, cnt) in enumerate(kijs):
                k_, i_, j_ = kij.unbind(1)
                v = pi[bb, i_, j_, k_]; order = v.argsort(descending=True)
                k_, i_, j_, v, cnt = k_[order], i_[order], j_[order], v[order], cnt[order]
                rec["img"].append(np.full(len(v), n0 + b0 + bb, np.int32))
                rec["kij"].append(torch.stack([k_, i_, j_], 1).cpu().numpy().astype(np.int16))
                rec["anchor"].append(anc[k_, i_, j_].cpu().numpy().astype(np.float32))
                rec["o"].append(o[bb, i_, j_].float().cpu().numpy()); rec["lq"].append(lq[bb, i_, j_, k_].float().cpu().numpy())
                rec["pi"].append(v.float().cpu().numpy()); rec["mult"].append(cnt.cpu().numpy().astype(np.int16))
        n0 += len(xs); del xs
    return {k: np.concatenate(v) for k, v in rec.items()}


t0 = time.time()
plan = {"heldout": (ho, "train", [0]), "test": (te, "val", [100, 101, 102, 103, 104]), "train": (tr, "train", [0])}
for s in sets:
    items, sub, seeds = plan[s]
    for mode in (("all",)):
        if s == "train" and mode not in ("N128", "all"):
            continue
        sd = seeds if (mode != "all") else seeds[:1]
        arr = {}
        for d, seed in enumerate(sd):
            r = run_set(items, os.path.join(DATA, sub), mode, seed)
            arr.update({f"d{d}_{k}": v for k, v in r.items()})
        np.savez_compressed(os.path.join(OUT, f"sp{split}_{s}_{mode}{'_quick' if quick else ''}.npz"),
                            keys=np.array([it["key"] for it in items]), T=T, **arr)
        print(f"{s} {mode}: {len(sd)} draws, {len(arr['d0_pi'])} windows in draw 0 ({len(arr['d0_pi'])/len(items):.1f}/image) {time.time()-t0:.0f}s", flush=True)
print("done", time.time() - t0, flush=True)
