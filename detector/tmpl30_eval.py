"""Fuse detector, reader and template fit-quality on the held-out set and evaluate on test (one split, one mode).

Usage: python tmpl30_eval.py SPLIT MODE
Arms (all start from the same detections; only scores/classes change, boxes are the detector's unless
the arm name ends in '+fitbox'):
  baseline      detector posterior unchanged (re-scored through the same pipeline: identity)
  verify        a*log p_det + fit-quality terms (no reader)
  read_unal     a*log p_det + b*log p_reader(unaligned patch at detector box)
  read_al       a*log p_det + b*log p_reader(template-aligned patch)
  full          read_al + fit-quality terms
  full+fitbox   full, boxes replaced by the fitted box of the chosen class's family
Fusion: z_c = a log p_det(c) + b log p_read(c) + beta_c + [c>=1] gamma_{fam(c)} . phi_{fam(c)}, multinomial
logistic regression on held-out detections (labels from GT matching, 0 = background), L2 1e-3 on gamma, beta.
Per-class NMS 0.5 and top 100 are re-applied; tau chosen on held-out (image error) for each arm.
Writes tmpl30/results/sp{k}_{MODE}.json with per-arm test metrics (per draw and mean).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
from tmpl30_reader import det_labels
_cwd = os.getcwd(); os.chdir(C.MC); sys.path.insert(0, C.MC); os.environ.setdefault("YOLO_OFFLINE", "1")
from pyramid_det import average_precision, best_tau
from torchvision.ops import batched_nms
os.chdir(_cwd)

split, MODE = int(sys.argv[1]), sys.argv[2]
KD = os.path.join(HERE, "tmpl30", f"k{split}"); OUTD = os.path.join(HERE, "tmpl30", "results"); os.makedirs(OUTD, exist_ok=True)
TG = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))
NC = len(C.CLASSES); FAM = torch.tensor(C.FAMILY)          # FAM[0] = -1
ARMS = ["baseline", "verify", "read_unal", "read_al", "full", "full+fitbox", "both", "both+fitbox"]
# both: a*log p_det + b*log p_read(aligned) + c*log p_read(unaligned) + fit-quality terms


def load(set_):
    src = np.load(os.path.join(HERE, "mc_dets2", f"sp{split}_{set_}_{MODE}.npz"))
    al = np.load(os.path.join(KD, f"align_{set_}_{MODE}.npz"))
    draws = sorted({int(k.split("_")[0][1:]) for k in al.files if k.endswith("_det_index")})
    out = []
    for d in draws:
        idx = al[f"d{d}_det_index"]
        ent = {"keys": src["keys"], "n_img": len(src["keys"]), "img": src[f"d{d}_img"][idx], "box": src[f"d{d}_box"][idx],
               "score": src[f"d{d}_score"][idx], "cls": src[f"d{d}_cls"][idx].astype(np.int64),
               "prob": src[f"d{d}_prob"][idx].astype(np.float32), **{k: al[f"d{d}_{k}"] for k in
               ("E0", "ET", "drift", "iou_move", "step", "lp_aligned", "lp_unaligned", "fit_box")}}
        out.append(ent)
    return out


def phi(e):
    """Fit-quality features per family: (n, 3, 7)."""
    E0, ET = np.maximum(e["E0"], 1e-6), np.maximum(e["ET"], 1e-6)
    f = np.concatenate([np.log(ET)[..., None], np.log(ET / E0)[..., None], np.abs(e["drift"]),
                        (1 - e["iou_move"])[..., None]], -1)
    return torch.tensor(f, dtype=torch.float32)


class Fusion(torch.nn.Module):
    def __init__(self, use_read, use_phi, nphi=7):
        super().__init__()
        self.use_read, self.use_phi = use_read, use_phi
        self.a = torch.nn.Parameter(torch.ones(())); self.b = torch.nn.Parameter(torch.zeros(()))
        self.c = torch.nn.Parameter(torch.zeros(()))
        self.beta = torch.nn.Parameter(torch.zeros(NC)); self.gamma = torch.nn.Parameter(torch.zeros(3, nphi))
        self.register_buffer("mu", torch.zeros(3, nphi)); self.register_buffer("sd", torch.ones(3, nphi))

    def forward(self, lpd, lpr, ph, lpr2=None):
        z = self.a * lpd + self.beta
        if self.use_read:
            z = z + self.b * lpr
        if lpr2 is not None:
            z = z + self.c * lpr2
        if self.use_phi:
            g = ((ph - self.mu) / self.sd * self.gamma).sum(-1)          # (n, 3) one term per family
            z = z + torch.cat([torch.zeros(len(z), 1), g[:, FAM[1:]]], 1)
        return z


def inputs(e, arm):
    lpd = torch.log(torch.tensor(e["prob"]).clamp_min(1e-6))
    lpr = torch.tensor(e["lp_aligned"] if arm in ("read_al", "full", "full+fitbox", "both", "both+fitbox") else e["lp_unaligned"])
    lpr2 = torch.tensor(e["lp_unaligned"]) if arm.startswith("both") else None
    return lpd, lpr, phi(e), lpr2


def fit_fusion(arm, e, y):
    m = Fusion(arm in ("read_unal", "read_al", "full", "full+fitbox", "both", "both+fitbox"),
               arm in ("verify", "full", "full+fitbox", "both", "both+fitbox"))
    lpd, lpr, ph, lpr2 = inputs(e, arm)
    m.mu.copy_(ph.mean(0)); m.sd.copy_(ph.std(0).clamp_min(1e-3))
    yt = torch.tensor(y); keep = yt >= 0
    opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(lpd[keep], lpr[keep], ph[keep], None if lpr2 is None else lpr2[keep]), yt[keep]) \
            + 1e-3 * (m.gamma.pow(2).sum() + m.beta.pow(2).sum())
        loss.backward(); return loss
    opt.step(closure)
    return m


def rescore(arm, m, e):
    if arm == "baseline":
        sc, cl = torch.tensor(e["score"]), torch.tensor(e["cls"])
    else:
        with torch.no_grad():
            q = torch.softmax(m(*inputs(e, arm)), 1)
        sc, cl = q[:, 1:].max(1); cl = cl + 1
    box = torch.tensor(e["box"])
    if arm.endswith("+fitbox"):
        fb = torch.tensor(e["fit_box"]); box = fb[torch.arange(len(fb)), FAM[cl]]
    img = torch.tensor(e["img"])
    dets = []
    for i in range(e["n_img"]):
        mi = torch.nonzero((img == i) & (sc >= 0.01))[:, 0]
        if len(mi):
            k = batched_nms(box[mi][:, [1, 0, 3, 2]], sc[mi], cl[mi], 0.5)[:100]; mi = mi[k]
        dets.append({"boxes": box[mi], "scores": sc[mi], "classes": cl[mi]})
    return dets


def gts_of(keys, tg):
    g = [torch.tensor(tg[str(k)]["gt"], dtype=torch.float32).reshape(-1, 5) for k in keys]
    ig = [torch.tensor(tg[str(k)]["ignore"], dtype=torch.float32).reshape(-1, 4) for k in keys]
    lab = [int(tg[str(k)]["label"]) for k in keys]
    return g, ig, lab


def metrics(dets, g, ig, lab, tau, freq, rare):
    from pyramid_det import box_iou
    ap = average_precision(dets, g, ig, n_cls=NC - 1)
    top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dets]
    pred = [c if s > tau else 0 for s, c in top]
    img_err = float(np.mean([p != l for p, l in zip(pred, lab)]))
    sig = [(p, l) for p, l in zip(pred, lab) if l > 0]; cls_err = float(np.mean([p != l for p, l in sig]))
    rec = sum(int((box_iou(gg[:, :4], d["boxes"]).max(1).values >= 0.5).sum()) for d, gg in zip(dets, g) if len(gg) and len(d["boxes"]))
    ngt = sum(len(gg) for gg in g)
    fam_map = {C.FAMILIES[f]: float(np.mean([ap[c] for c in ap if C.FAMILY[c] == f])) for f in range(3)}
    return {"mAP": float(np.mean(list(ap.values()))), "mAP_frequent": float(np.mean([ap[c] for c in freq if c in ap])),
            "mAP_rare": float(np.mean([ap[c] for c in rare if c in ap])), "box_recall": rec / ngt,
            "image_error": img_err, "class_error_signal": cls_err, "mAP_family": fam_map, "AP": {int(c): float(v) for c, v in ap.items()}}


def main():
    t0 = time.time()
    H = load("heldout")[0]; Tst = load("test")
    yh = det_labels(H["keys"], H["img"], H["box"], TG["train"])
    gh, ih, lh = gts_of(H["keys"], TG["train"]); gt_, it_, lt = gts_of(Tst[0]["keys"], TG["val"])
    import collections
    ngt = collections.Counter(int(c) for gg in gt_ for c in gg[:, 4].tolist())
    freq = [c for c in range(1, NC) if ngt[c] >= 10]; rare = [c for c in range(1, NC) if 0 < ngt[c] < 10]
    res = {"split": split, "mode": MODE, "n_heldout_dets": int(len(yh)), "arms": {}}
    for arm in ARMS:
        m = None if arm == "baseline" else fit_fusion(arm, H, yh)
        dh = rescore(arm, m, H)
        top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
        herr, tau = best_tau(top, lh)
        hm = metrics(dh, gh, ih, lh, tau, freq, rare)
        draws = [metrics(rescore(arm, m, e), gt_, it_, lt, tau, freq, rare) for e in Tst]
        mean = {k: float(np.mean([d[k] for d in draws])) for k in ("mAP", "mAP_frequent", "mAP_rare", "box_recall", "image_error", "class_error_signal")}
        mean["mAP_family"] = {f: float(np.mean([d["mAP_family"][f] for d in draws])) for f in C.FAMILIES}
        res["arms"][arm] = {"tau": tau, "heldout_mAP": hm["mAP"], "heldout_image_error": herr, "test": mean,
                            "test_draws": [{k: v for k, v in d.items() if k != "AP"} for d in draws],
                            "AP_per_class": {c: float(np.mean([d["AP"].get(c, np.nan) for d in draws])) for c in draws[0]["AP"]},
                            "params": None if m is None else {"a": float(m.a), "b": float(m.b), "c": float(m.c), "gamma": m.gamma.detach().tolist()}}
        print(f"{arm:12s} held-out {hm['mAP']:.4f} | test mAP {mean['mAP']:.4f} img err {mean['image_error']:.4f} "
              f"cls err {mean['class_error_signal']:.4f} | " + " ".join(f"{f} {v:.3f}" for f, v in mean["mAP_family"].items()), flush=True)
    json.dump(res, open(os.path.join(OUTD, f"sp{split}_{MODE}.json"), "w"), indent=1)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
