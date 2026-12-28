#!/usr/bin/env python
"""Test evaluation of one detector run (5-scale MC: pyramid_det.py; 1-scale MC / dense: single_det.py) with the
protocol of eval_compare.py, so that every training seed can be evaluated on its own.

Protocol: the split is the one recorded in RUN/history.json (fallback splits/allsl_seed0), the checkpoint the
one in RUN/selection.json (held-out mAP). MC models: sampling temperature T chosen on the held-out set
(N = 16, 2 draws, T in {1, 0.5, 0.33, 0.25}). Per inference mode the image threshold tau is chosen on the
held-out set (image error). Test: MC modes N16 / N64 with 5 draws (seeds 100-104) and the all-windows pass;
dense models one dense pass. Reports mAP@0.5 (mean, sd over draws), frequent / rare mAP, per-class AP,
box recall, image / presence / class error, per size band mAP and recall at tau, windows per image and
(unless --no_timing) median time per image.

Usage: python eval_single.py RUN [RUN ...] [--no_timing] [--quick] [--out FILE] [--data data/mtsd_allsl_1280]
                             [--modes N16,N64,N128,exhaustive] [--merge]
  --modes  inference modes to evaluate (default N16,N64,exhaustive for MC; any N<k> means k MC samples)
  --merge  add those modes to an existing test_metrics_eval_single.json, reusing its T, keeping its other arms
Writes RUN/test_metrics_eval_single.json per run (or --out for a single run).
"""
import sys, os, json, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from train_mtsd import dinov3_from_argv
if __name__ == "__main__":
    sys.argv = dinov3_from_argv(sys.argv)   # --dinov3_repo DIR / --dinov3_weights FILE
from pyramid_det import PyramidDet, evaluate, best_tau, load_split, box_iou, average_precision
from pyramid_ats import load_splits, load_ckpt
from single_det import SingleDet

DATA, DS, TGF = "data/mtsd_allsl_1280", "mtsd_allsl.json", "det_targets_allsl.json"
BANDS = [(0, 28), (28, 40), (40, 55), (55, 1e9)]
BNAME = ["<28", "28-40", "40-55", ">=55"]
dev = "cuda"


class Data:
    """Held-out and test sets of one split, and the frequent / rare class groups (>= 10 test signs)."""

    def __init__(self, splits=None, labels=None, quick=False, data=DATA):
        TG = json.load(open(TGF)); self.classes = json.load(open(DS))["meta"]["classes"]; self.K = K = len(self.classes)
        _, ho, te = load_splits(DS, splits, labels, data_root=data)
        if quick:
            ho, te = ho[::6], te[::8]
        self.splits = splits or "splits/allsl_seed0"
        self.hx, self.hg, self.hi, self.hl = load_split(TG["train"], ho, os.path.join(data, "train"))
        self.tx, self.tg, self.ti, self.tl = load_split(TG["val"], te, os.path.join(data, "val"))
        self.ngt = collections.Counter(int(c) for g in self.tg for c in g[:, 4].tolist())
        self.freq = [c for c in range(1, K) if self.ngt[c] >= 10]; self.rare = [c for c in range(1, K) if 0 < self.ngt[c] < 10]


def gsize(g):
    return torch.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))


def band_metrics(D, dets, tau):
    """Per size band: mAP over classes with GT in the band (out-of-band GT become ignore regions; unmatched
    detections whose size is outside the band are dropped) and recall at tau with the correct class."""
    out = {}
    for (lo, hi), nm in zip(BANDS, BNAME):
        g2, i2, d2 = [], [], []
        n_in = hit = 0
        for d, g, ig in zip(dets, D.tg, D.ti):
            s = gsize(g) if len(g) else torch.zeros(0)
            inb = (s >= lo) & (s < hi)
            gi = g[inb]; g2.append(gi); i2.append(torch.cat([ig.reshape(-1, 4), g[~inb][:, :4]]))
            bs = gsize(d["boxes"]) if len(d["boxes"]) else torch.zeros(0)
            keep = (bs >= lo) & (bs < hi)
            if len(gi) and len(d["boxes"]):
                keep |= box_iou(d["boxes"], gi[:, :4]).max(1).values >= 0.5
            d2.append({"boxes": d["boxes"][keep], "scores": d["scores"][keep], "classes": d["classes"][keep]})
            n_in += len(gi)
            for b in gi:
                m = (d["classes"] == int(b[4])) & (d["scores"] > tau)
                if m.any() and float(box_iou(b[None, :4], d["boxes"][m]).max()) >= 0.5:
                    hit += 1
        aps = average_precision(d2, g2, i2, n_cls=D.K - 1)
        out[nm] = {"n_gt": n_in, "mAP": float(np.mean(list(aps.values()))) if aps else float("nan"), "recall_at_tau": hit / max(n_in, 1)}
    return out


def summarize(D, r, tau):
    ap = {c: float(np.mean([e["AP"].get(c, np.nan) for e in r])) for c in range(1, D.K) if D.ngt[c] > 0}
    bm = [band_metrics(D, e["dets"], tau) for e in r]
    bands = {nm: {k: float(np.mean([b[nm][k] for b in bm])) for k in ("n_gt", "mAP", "recall_at_tau")} for nm in BNAME}
    return {"mAP_mean": float(np.mean([e["mAP"] for e in r])), "mAP_std": float(np.std([e["mAP"] for e in r])),
            "mAP_draws": [float(e["mAP"]) for e in r],
            "mAP_frequent": float(np.mean([ap[c] for c in D.freq if c in ap])), "mAP_rare": float(np.mean([ap[c] for c in D.rare if c in ap])),
            "AP_per_class": {D.classes[c]: v for c, v in ap.items()}, "bands": bands,
            **{k: float(np.mean([e[k] for e in r])) for k in ("box_recall", "image_error", "presence_error", "class_error_signal")},
            "windows_per_image": float(np.mean([np.mean([len(d["anchors"]) for d in e["dets"]]) for e in r]))}


@torch.no_grad()
def timing(D, m, mode, T, n=60):
    ts, tt = [], []
    for it, x in enumerate(D.tx[:n]):
        xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        torch.cuda.synchronize(); t0 = time.time()
        if mode == "dense":
            m.detect(xt)
        else:
            m.detect(xt, N=int(mode[1:]) if mode.startswith("N") else 16, exhaustive=mode == "exhaustive", T=T)
        torch.cuda.synchronize(); t1 = time.time()
        lv = (2,) if isinstance(m, SingleDet) else (2, 3, 4)
        m.level_maps(xt, lv); torch.cuda.synchronize(); t2 = time.time()
        if it >= 5:
            ts.append(t1 - t0); tt.append(t2 - t1)
    return {"ms_per_image": 1000 * float(np.median(ts)), "ms_dense_trunk": 1000 * float(np.median(tt))}


def kind_of(run):
    """('5-scale MC' | '1-scale MC' | '1-scale dense', model, args) from RUN/history.json."""
    A = json.load(open(os.path.join(run, "history.json")))["args"]
    if A.get("mode") in ("mc", "dense"):      # single_det.py runs, which now also record a trunk
        return ("1-scale dense" if A["mode"] == "dense" else "1-scale MC"), A
    if "trunk" in A:
        return "5-scale MC", A
    return "1-scale MC", A


def evaluate_run(run, D, do_timing=True, log=print, modes=None, prev=None):
    """modes: inference modes to evaluate (default N16 / N64 / all windows for MC, dense otherwise); any
    'N<k>' is k Monte Carlo samples. prev: an earlier result dict to merge into — its sampling temperature T
    is reused instead of re-running the held-out sweep, so the arms already in it stay exactly as published."""
    name, A = kind_of(run)
    sel = json.load(open(os.path.join(run, "selection.json")))
    K = D.K
    m = (PyramidDet(K, trunk=A["trunk"], sparse_patch=A["sparse_patch"], trunk_weights=A.get("trunk_weights"))
         if name == "5-scale MC"
         else SingleDet(K, mode="dense" if name == "1-scale dense" else "mc",
                        trunk=A.get("trunk", "s2b2"), trunk_weights=A.get("trunk_weights"))).to(dev)
    ck = os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/")))   # runs may be renamed / moved (or Windows)
    ck = ck if os.path.exists(ck) else sel["best_path"]
    load_ckpt(m, ck, dev); m.eval()
    arm = {"run": run, "model": name, "seed": A.get("seed"), "splits": D.splits, "checkpoint": ck,
           "epoch": sel.get("best_epoch"), "trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad)}
    if name.endswith("MC"):
        if prev and prev.get("T") is not None:              # merging: keep the temperature of the published run
            T = prev["T"]; arm["heldout_T_sweep"] = prev.get("heldout_T_sweep")
        else:
            sw = {T: float(np.mean([evaluate(m, D.hx, D.hg, D.hi, D.hl, dev, N=16, T=T, seed=s, n_cls=K - 1)["mAP"] for s in range(2)]))
                  for T in (1.0, 0.5, 0.33, 0.25)}
            T = max(sw, key=sw.get); arm["heldout_T_sweep"] = sw
        modes = modes or ("N16", "N64", "exhaustive")
    else:
        T = 1.0; modes = modes or ("dense",)
    arm["T"] = T; log(f"{run} ({name}, seed {arm['seed']}, epoch {arm['epoch']}): T {T}")
    for mode in modes:
        kw = dict(N=int(mode[1:]) if mode.startswith("N") else 16, exhaustive=mode == "exhaustive", T=T, n_cls=K - 1)
        bt = 1 if mode == "exhaustive" and name == "5-scale MC" else 4
        eh = evaluate(m, D.hx, D.hg, D.hi, D.hl, dev, seed=0, batch=bt, **kw)
        herr, tau = best_tau(eh["top"], D.hl)
        nd = 5 if mode.startswith("N") else 1
        r = [evaluate(m, D.tx, D.tg, D.ti, D.tl, dev, tau=tau, seed=100 + s, batch=bt, **kw) for s in range(nd)]
        s = summarize(D, r, tau); s.update({"tau": tau, "heldout_mAP": eh["mAP"], "heldout_image_error": herr})
        if do_timing:
            s.update(timing(D, m, mode, T))
        arm[mode] = s
        log(f"  {mode}: mAP {s['mAP_mean']:.4f}±{s['mAP_std']:.4f} freq {s['mAP_frequent']:.3f} rare {s['mAP_rare']:.3f} "
            f"img err {s['image_error']:.3f} | bands " + " ".join(f"{k}:{v['mAP']:.3f}/{v['recall_at_tau']:.3f}" for k, v in s["bands"].items())
            + f" | {s['windows_per_image']:.0f} windows" + (f", {s['ms_per_image']:.1f} ms (trunk {s['ms_dense_trunk']:.1f})" if do_timing else ""))
    del m; torch.cuda.empty_cache()
    return arm


def main():
    argv = sys.argv[1:]
    flags = {a for a in argv if a in ("--no_timing", "--quick", "--merge")}
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    data = argv[argv.index("--data") + 1] if "--data" in argv else DATA
    modes = tuple(argv[argv.index("--modes") + 1].split(",")) if "--modes" in argv else None
    runs = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in ("--out", "--data", "--modes"))]
    if not runs:
        raise SystemExit(__doc__)
    cache = {}
    for run in runs:
        A = kind_of(run)[1]
        key = (A.get("splits"), A.get("labels"))
        if key not in cache:
            cache[key] = Data(*key, quick="--quick" in flags, data=data)
        path = out if (out and len(runs) == 1) else os.path.join(run, "test_metrics_eval_single.json" if "--quick" not in flags
                                                                 else "test_metrics_eval_single_quick.json")
        prev = json.load(open(path)) if ("--merge" in flags and os.path.exists(path)) else None
        arm = evaluate_run(run, cache[key], do_timing="--no_timing" not in flags, modes=modes, prev=prev)
        arm["protocol"] = __doc__.split("\n\n")[1]
        if prev:                                   # keep every arm and field already in the file
            prev.update(arm); arm = prev
        json.dump(arm, open(path, "w"), indent=1); print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
