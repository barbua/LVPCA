"""Evaluation of the no-template ablation (proposal network + reader), one or more partitions.

Usage: python notmpl_eval.py SPLIT [SPLIT ...]   (run from the directory holding ./notmpl; gpu env)
Candidates: notmpl/k{k}/greedy_{heldout,test}_all.npz (box = proposal window), reader log-probabilities
notmpl/k{k}/greedy_{set}_all_lpnt.npz. Fusion = the 'reader+prop' arm of tmpl30_greedy_eval.py (reader log posterior +
[c>=1] w . standardized (o, log q, log pi, log mult)), multinomial logistic regression on held-out candidates (L-BFGS,
L2 1e-3), labels from matching the window to GT; tau_s prefix rule, NMS, tau_img and metrics exactly as native_eval.py.
Writes notmpl/results/sp{k}_nt.json.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, collections, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_bytes as B
import native_eval as NE
OUT = os.path.join(os.getcwd(), "notmpl")


def load(k, set_):
    z = np.load(os.path.join(OUT, f"k{k}", f"greedy_{set_}_all.npz")); zl = np.load(os.path.join(OUT, f"k{k}", f"greedy_{set_}_all_lpnt.npz"))
    return [dict(keys=z["keys"], n_img=len(z["keys"]), img=z[f"d{d}_img"], round=z[f"d{d}_round"], box=z[f"d{d}_anchor"],
                 o=z[f"d{d}_o"], lq=z[f"d{d}_lq"], pi=z[f"d{d}_pi"], s=z[f"d{d}_s"], mult=z[f"d{d}_mult"], lp=zl[f"d{d}_lp"])
            for d in sorted({int(q.split("_")[0][1:]) for q in z.files if q.endswith("_round")})]


def feats(e):
    prop = torch.tensor(np.stack([e["o"], e["lq"], np.log(np.maximum(e["pi"], 1e-12)), np.log(e["mult"].astype(np.float32))], 1), dtype=torch.float32)
    return torch.tensor(e["lp"], dtype=torch.float32), prop


class Fusion(torch.nn.Module):
    def __init__(s, nprop=4):
        super().__init__()
        s.b = torch.nn.Parameter(torch.ones(())); s.beta = torch.nn.Parameter(torch.zeros(B.NC)); s.w = torch.nn.Parameter(torch.zeros(nprop))
        s.register_buffer("pm", torch.zeros(nprop)); s.register_buffer("ps", torch.ones(nprop))

    def forward(s, lp, prop):
        z = s.b * lp + s.beta; add = torch.zeros(len(z), B.NC)
        add[:, 1:] += (((prop - s.pm) / s.ps) * s.w).sum(1, keepdim=True)
        return z + add


def fit(e, y):
    m = Fusion(); lp, prop = feats(e); m.pm.copy_(prop.mean(0)); m.ps.copy_(prop.std(0).clamp_min(1e-3))
    yt = torch.tensor(y); keep = yt >= 0
    opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(lp[keep], prop[keep]), yt[keep]) + 1e-3 * (m.beta.pow(2).sum() + m.w.pow(2).sum())
        loss.backward(); return loss
    opt.step(closure); return m


def detections(m, e, keep):
    with torch.no_grad():
        q = torch.softmax(m(*feats(e)), 1)
    sc, cl = q[:, 1:].max(1); cl = cl + 1; box = torch.tensor(e["box"]); img = torch.tensor(e["img"]); kp = torch.tensor(keep); dets = []
    for i in range(e["n_img"]):
        mi = torch.nonzero((img == i) & kp & (sc >= 0.01))[:, 0]
        if len(mi):
            k_ = B.batched_nms(box[mi][:, [1, 0, 3, 2]], sc[mi], cl[mi], 0.5)[:100]; mi = mi[k_]
        dets.append({"boxes": box[mi], "scores": sc[mi], "classes": cl[mi]})
    return dets


def run(k):
    H = load(k, "heldout")[0]; Tst = load(k, "test")
    yh = B.det_labels(H["keys"], H["img"], H["box"], B.TG["train"]); m = fit(H, yh)
    gh, ih, lh = B.gts_of(H["keys"], B.TG["train"]); gt_, it_, lt = B.gts_of(Tst[0]["keys"], B.TG["val"])
    ngt = collections.Counter(int(c) for gg in gt_ for c in gg[:, 4].tolist())
    freq = [c for c in range(1, B.NC) if ngt[c] >= 10]; rare = [c for c in range(1, B.NC) if 0 < ngt[c] < 10]
    res = {"split": k, "tag": "nt", "taus": {}}
    for tau in B.TAUS:
        kh = B.prefix_mask(H, tau); dh = detections(m, H, kh)
        top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
        _, timg = B.best_tau(top, lh); hm = NE.metrics(dh, gh, ih, lh, timg, freq, rare)
        dr, nref = [], []
        for e in Tst:
            kt = B.prefix_mask(e, tau); nref.append(kt.sum() / e["n_img"]); dr.append(NE.metrics(detections(m, e, kt), gt_, it_, lt, timg, freq, rare))
        t = {q: float(np.mean([d[q] for d in dr])) for q in dr[0]}; t["refinements_per_image"] = float(np.mean(nref))
        res["taus"][str(tau)] = {"tau_img": timg, "heldout_mAP": hm["mAP"], "heldout_refinements": float(kh.sum() / H["n_img"]), "test": t}
    res["heldout_tau"] = max(res["taus"], key=lambda q: res["taus"][q]["heldout_mAP"])
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); json.dump(res, open(os.path.join(OUT, "results", f"sp{k}_nt.json"), "w"), indent=1)
    t = res["taus"][res["heldout_tau"]]["test"]
    print(f"split {k} no template, heldout tau_s {res['heldout_tau']}: test mAP {t['mAP']:.4f} recall {t['box_recall']:.4f} "
          f"cls err {t['class_error_signal']:.4f} windows/frame {t['refinements_per_image']:.2f}", flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(int(a))
