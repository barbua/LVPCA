"""Score fusion (held-out) and test evaluation of the greedy MC-proposal + template detector, one split and mode.

Usage: python tmpl30_greedy_eval.py SPLIT MODE
Candidates: tmpl30/k{k}/greedy_{heldout,test}_{MODE}.npz. Box = fitted box of the lowest-energy family.
Fusion arms (multinomial logistic regression on held-out candidates, labels from matching the fitted box to GT):
  reader      z_c = b log p_read(c) + beta_c
  reader+prop reader + [c>=1] w . (o_ij, log q, log pi, log mult)
  full        reader+prop + [c>=1] gamma_{fam(c)} . phi_{fam(c)} (template fit quality) + chosen-family match
Class = argmax_{c>=1} q(c), score = q(c*); per-class NMS 0.5, top 100. Stopping thresholds: a threshold tau_s keeps,
per image, the candidates before the first one with s = sigmoid(o) q < tau_s (a prefix of the greedy sequence).
Writes tmpl30/results_greedy/sp{k}_{MODE}.json.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
from tmpl30_reader import det_labels
import tmpl30_eval as E                  # metrics(), gts_of(), best_tau, batched_nms (parses the same SPLIT MODE argv)

split, MODE = int(sys.argv[1]), sys.argv[2]
KD = os.path.join(HERE, C.ROOT, f"k{split}"); OUTD = os.path.join(HERE, C.ROOT, "results_greedy"); os.makedirs(OUTD, exist_ok=True)
TG = E.TG; NC = E.NC; FAM = E.FAM
ARMS = ["reader", "reader+prop", "full"]
LPTAG = sys.argv[sys.argv.index("--lp") + 1] if "--lp" in sys.argv else ""     # "" = reader output stored in the greedy file
TAUS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]


def load(set_):
    z = np.load(os.path.join(KD, f"greedy_{set_}_{MODE}.npz")); out = []
    zl = np.load(os.path.join(KD, f"greedy_{set_}_{MODE}_lp{LPTAG}.npz")) if LPTAG else None
    for d in sorted({int(k.split("_")[0][1:]) for k in z.files if k.endswith("_round")}):
        g = lambda k: z[f"d{d}_{k}"]
        fam = g("fam"); fb = g("fit_box")
        out.append(dict(keys=z["keys"], n_img=len(z["keys"]), img=g("img"), round=g("round"), box=fb[np.arange(len(fam)), fam], fam=fam,
                        o=g("o"), lq=g("lq"), pi=g("pi"), s=g("s"), mult=g("mult"), lp=(zl[f"d{d}_lp"] if zl is not None else g("lp")),
                        E0=g("E0"), ET=g("ET"), drift=g("drift"), iou_move=g("iou_move")))
    return out


def feats(e):
    prop = torch.tensor(np.stack([e["o"], e["lq"], np.log(np.maximum(e["pi"], 1e-12)), np.log(e["mult"].astype(np.float32))], 1), dtype=torch.float32)
    E0, ET = np.maximum(e["E0"], 1e-6), np.maximum(e["ET"], 1e-6)
    ph = np.concatenate([np.log(ET)[..., None], np.log(ET / E0)[..., None], np.abs(e["drift"]), (1 - e["iou_move"])[..., None]], -1)
    ph = np.concatenate([ph, (np.arange(3)[None, :] == e["fam"][:, None]).astype(np.float32)[..., None]], -1)   # chosen-family flag
    return torch.tensor(e["lp"], dtype=torch.float32), prop, torch.tensor(ph, dtype=torch.float32)


class Fusion(torch.nn.Module):
    def __init__(self, arm, nprop=4, nphi=8):
        super().__init__(); self.arm = arm
        self.b = torch.nn.Parameter(torch.ones(())); self.beta = torch.nn.Parameter(torch.zeros(NC))
        self.w = torch.nn.Parameter(torch.zeros(nprop)); self.gamma = torch.nn.Parameter(torch.zeros(3, nphi))
        for nm, n in (("pm", nprop), ("ps", nprop)):
            self.register_buffer(nm, torch.zeros(n) if nm == "pm" else torch.ones(n))
        self.register_buffer("fm", torch.zeros(3, nphi)); self.register_buffer("fs", torch.ones(3, nphi))

    def forward(self, lp, prop, ph):
        z = self.b * lp + self.beta
        add = torch.zeros(len(z), NC)
        if self.arm in ("reader+prop", "full"):
            add[:, 1:] += (((prop - self.pm) / self.ps) * self.w).sum(1, keepdim=True)
        if self.arm == "full":
            g = (((ph - self.fm) / self.fs) * self.gamma).sum(-1)                   # (n, 3)
            add[:, 1:] += g[:, FAM[1:]]
        return z + add


def fit_fusion(arm, e, y):
    m = Fusion(arm); lp, prop, ph = feats(e)
    m.pm.copy_(prop.mean(0)); m.ps.copy_(prop.std(0).clamp_min(1e-3)); m.fm.copy_(ph.mean(0)); m.fs.copy_(ph.std(0).clamp_min(1e-3))
    yt = torch.tensor(y); keep = yt >= 0
    opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(lp[keep], prop[keep], ph[keep]), yt[keep]) + 1e-3 * (m.gamma.pow(2).sum() + m.beta.pow(2).sum() + m.w.pow(2).sum())
        loss.backward(); return loss
    opt.step(closure); return m


def prefix_mask(e, tau):
    """Keep, per image, the candidates before the first one with s < tau (greedy order = round)."""
    keep = np.zeros(len(e["img"]), bool)
    for i in np.unique(e["img"]):
        m = np.nonzero(e["img"] == i)[0]; m = m[np.argsort(e["round"][m])]
        bad = np.nonzero(e["s"][m] < tau)[0]; n = bad[0] if len(bad) else len(m); keep[m[:n]] = True
    return keep


def detections(m, e, keep):
    with torch.no_grad():
        q = torch.softmax(m(*feats(e)), 1)
    sc, cl = q[:, 1:].max(1); cl = cl + 1; box = torch.tensor(e["box"]); img = torch.tensor(e["img"]); kp = torch.tensor(keep)
    dets = []
    for i in range(e["n_img"]):
        mi = torch.nonzero((img == i) & kp & (sc >= 0.01))[:, 0]
        if len(mi):
            k = E.batched_nms(box[mi][:, [1, 0, 3, 2]], sc[mi], cl[mi], 0.5)[:100]; mi = mi[k]
        dets.append({"boxes": box[mi], "scores": sc[mi], "classes": cl[mi]})
    return dets


def main():
    t0 = time.time()
    H = load("heldout")[0]; Tst = load("test")
    yh = det_labels(H["keys"], H["img"], H["box"], TG["train"])
    gh, ih, lh = E.gts_of(H["keys"], TG["train"]); gt_, it_, lt = E.gts_of(Tst[0]["keys"], TG["val"])
    ngt = collections.Counter(int(c) for gg in gt_ for c in gg[:, 4].tolist())
    freq = [c for c in range(1, NC) if ngt[c] >= 10]; rare = [c for c in range(1, NC) if 0 < ngt[c] < 10]
    res = {"split": split, "mode": MODE, "n_heldout_cand": int(len(yh)), "arms": {}}
    for arm in ARMS:
        m = fit_fusion(arm, H, yh); res["arms"][arm] = {}
        for tau in TAUS:
            kh = prefix_mask(H, tau); dh = detections(m, H, kh)
            top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
            herr, timg = E.best_tau(top, lh); hm = E.metrics(dh, gh, ih, lh, timg, freq, rare)
            draws, nref = [], []
            for e in Tst:
                kt = prefix_mask(e, tau); nref.append(kt.sum() / e["n_img"])
                draws.append(E.metrics(detections(m, e, kt), gt_, it_, lt, timg, freq, rare))
            mean = {k: float(np.mean([d[k] for d in draws])) for k in ("mAP", "mAP_frequent", "mAP_rare", "box_recall", "image_error", "class_error_signal")}
            mean["mAP_family"] = {f: float(np.mean([d["mAP_family"][f] for d in draws])) for f in C.FAMILIES}
            mean["refinements_per_image"] = float(np.mean(nref))
            res["arms"][arm][str(tau)] = {"tau_img": timg, "heldout_mAP": hm["mAP"], "heldout_refinements": float(kh.sum() / H["n_img"]), "test": mean}
            print(f"{arm:11s} tau_s {tau:<5} | held-out {hm['mAP']:.4f} | test mAP {mean['mAP']:.4f} recall {mean['box_recall']:.3f} img err {mean['image_error']:.4f} "
                  f"cls err {mean['class_error_signal']:.4f} | {mean['refinements_per_image']:.2f} refinements/image", flush=True)
    res["reader"] = LPTAG or "1"
    json.dump(res, open(os.path.join(OUTD, f"sp{split}_{MODE}" + (f"_lp{LPTAG}" if LPTAG else "") + ".json"), "w"), indent=1)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
