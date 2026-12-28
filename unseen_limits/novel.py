"""Self-aligning family templates on unseen speed limits (Sensors paper, Dec 2026).

One template per family (round / white / yellow), trained per detection partition k as in tmpl30_train.py (features)
and fam_fit.py --mode pixel (pixels): 20-component PCA with projected appearance, CNN fitter trained by BPTT
(T=10, 3000 steps, bs 64, lr 1e-4, warm-up 200, cosine, clip 1, fixed-point term), centered crops, PERT_TRAIN starts,
annotation targets, checkpoint by inner-val IoU@10. Inputs: DINOv3 stem+stage 0 ("dinov3"), COCO-pretrained YOLOv8s
layers 0-4 never trained on MTSD ("yolococo"), or RGB pixels ("pixel").
Variants: A = all classes, full family mask; B = held-out classes removed from fit and inner val, full mask;
          C = held-out classes removed, digit-blind mask (novel_masks.digitless).
Held-out classes (mtsd_allsl class ids): 4 (60 g1), 8 (90 g1), 16 (35 g2), 21 (100 g3), 11 (compl. 45), 20 (compl. 70).

Usage: python novel.py train FEAT VARIANT K       -> runs/{FEAT}_{VARIANT}/k{K}/templates.pt, fit_log.json
       python novel.py eval FEAT VARIANT K        -> eval/{FEAT}_{VARIANT}_k{K}.csv
Eval sets (fam_eval.py protocol: 8 starts from (0.30, 0.25, 0.10) and 8 wide (0.5, 0.4, 0.15), seed 777, 100 steps,
target = annotated box): seen_test (MTSD val, other classes), unseen_test (MTSD val, held-out classes), unseen_train
(MTSD train, held-out classes; never seen by B or C, nor by DINOv3, COCO-YOLOv8s or pixels). A is evaluated on the
test sets only (its fit sets contain held-out-class training signs)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, math, time
import numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(1, RP.DETECTOR)
os.environ.pop("LVPCA_SPLIT", None); os.environ.pop("LVPCA_DATASET", None); os.environ["TMPL30_FEAT"] = "dinov3"
import tmpl30_common as C
import feat_aam as FA
from aam_model import perturb_pose, box_iou
from novel_masks import family_mask, digitless

HOLDOUT = [4, 8, 16, 21, 11, 20]
CROPS = os.path.join(RP.DETECTOR, "tmpl30")
dev = "cuda"; STEPS = int(os.environ.get("NOVEL_STEPS", 3000))
PERTS = {"dist_train": (0.30, 0.25, 0.10), "dist_wide": (0.5, 0.4, 0.15)}


class GSpace(torch.nn.Module):
    """FeatSpace on the mask's grid (26x24 features, 51x48 pixels); same sampling and normalization as feat_aam."""
    def __init__(self, mask):
        super().__init__()
        mask = np.asarray(mask, bool); ph, pw = mask.shape
        self.register_buffer("mask", torch.tensor(mask)); iy, ix = np.nonzero(mask)
        self.register_buffer("u", torch.tensor((ix + 0.5) / pw - 0.5, dtype=torch.float32))
        self.register_buffer("v", torch.tensor((iy + 0.5) / ph - 0.5, dtype=torch.float32))
        self.ph, self.pw, self.P, self.margin = ph, pw, int(mask.sum()), 0.0
    sample = FA.FeatSpace.sample
    normalize = staticmethod(FA.FeatSpace.normalize)
    to_image = FA.FeatSpace.to_image


def to_pose(box):
    b = torch.as_tensor(box, dtype=torch.float32)
    return torch.stack([b[:, 0], b[:, 1], b[:, 2].log(), b[:, 3].log()], 1)


def partitions(tr, k):
    sdir = os.path.join(C.MC, "splits", f"allsl_seed{k}")
    k_tr = set(pd.read_csv(os.path.join(sdir, "train.csv")).key); k_ho = set(pd.read_csv(os.path.join(sdir, "heldout.csv")).key)
    rng = np.random.default_rng(k); imgs_tr = np.array(sorted(k_tr)); rng.shuffle(imgs_tr)
    k_val = set(imgs_tr[: int(round(0.1 * len(imgs_tr)))]); keys = tr["key"]
    return {"fit": np.array([x in k_tr and x not in k_val for x in keys]), "val": np.array([x in k_val for x in keys]),
            "heldout": np.array([x in k_ho for x in keys])}


def front(feat, k):
    if feat == "dinov3":
        return FA.FrontEnd().to(dev).eval()
    from tmpl30_yolo import YoloFront
    return YoloFront(k, weights="coco").to(dev).eval()


@torch.no_grad()
def raw_features(fe, imgs, bs=48):
    out = []
    for i in range(0, len(imgs), bs):
        I = torch.from_numpy(imgs[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255
        out.append(fe(I).half())
    return torch.cat(out)


@torch.no_grad()
def channel_pca(fe, imgs, box):
    """32-channel PCA of feature pixels inside the annotation boxes (tmpl30_train.py)."""
    CIN = raw_features(fe, imgs[:2]).shape[1]
    G = torch.zeros(CIN, CIN, device=dev, dtype=torch.float64); s1 = torch.zeros(CIN, device=dev, dtype=torch.float64); n = 0
    for i in range(0, len(imgs), 48):
        Fm = raw_features(fe, imgs[i:i + 48]).float()
        m = FA.box_pixel_mask(torch.as_tensor(box[i:i + 48], device=dev), Fm.shape[-1], stride=160.0 / Fm.shape[-1])
        X = Fm.permute(0, 2, 3, 1)[m].double(); G += X.T @ X; s1 += X.sum(0); n += len(X)
    mu = s1 / n; Cov = (G - n * torch.outer(mu, mu)) / (n - 1)
    ev, V = torch.linalg.eigh(Cov); o = ev.argsort(descending=True); ev, V = ev[o], V[:, o]
    return mu.float(), V[:, :FA.NCH].T.float().contiguous(), float(ev[:FA.NCH].sum() / ev.sum())


@torch.no_grad()
def project(fe, mu, W, imgs):
    out = []
    for i in range(0, len(imgs), 48):
        Fm = raw_features(fe, imgs[i:i + 48]).float()
        out.append(torch.einsum("bchw,kc->bkhw", Fm - mu[None, :, None, None], W).half())
    return torch.cat(out)


def inputs(feat, k, ck, imgs):
    if feat == "pixel":
        return torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).half() / 255
    fe = front(feat, k); F = project(fe, ck["chan_mean"].to(dev), ck["chan_W"].to(dev), imgs); del fe; torch.cuda.empty_cache()
    return F


def make_fit(feat, space, pca):
    fit = FA.FeatFitter(space, pca, "cnn").to(dev)
    if feat == "pixel":
        fit.reg = FA.FeatRegressor(C=3, ph=space.ph, pw=space.pw).to(dev)
    return fit


def train(feat, variant, k):
    out = os.path.join(HERE, os.environ.get("NOVEL_RUNS", "runs"), f"{feat}_{variant}", f"k{k}"); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "templates.pt")):
        return
    t0 = time.time()
    tr = np.load(os.path.join(CROPS, "gt_crops_train.npz"))
    part = partitions(tr, k)
    if variant in ("B", "C"):
        keep = ~np.isin(tr["cls"], HOLDOUT)
        part["fit"] &= keep; part["val"] &= keep
    ck = {"split": k, "feat": feat, "variant": variant, "holdout": HOLDOUT if variant != "A" else [], "families": {}}
    log = {"split": k, "feat": feat, "variant": variant, "n": {p: int(v.sum()) for p, v in part.items()}, "families": {}}
    if feat == "pixel":
        Ftr = torch.from_numpy(tr["images"]).to(dev).permute(0, 3, 1, 2).half() / 255; ph, pw = 51, 48
    else:
        fe = front(feat, k); fi = np.nonzero(part["fit"])[0]
        mu, W, var = channel_pca(fe, tr["images"][fi], tr["box"][fi]); ck.update(chan_mean=mu.cpu(), chan_W=W.cpu()); log["channel_pca_var"] = var
        Ftr = project(fe, mu, W, tr["images"]); del fe; torch.cuda.empty_cache(); ph, pw = FA.PH, FA.PW
    Ptr = to_pose(tr["box"]).to(dev)
    print(f"{feat} {variant} k{k}: inputs {tuple(Ftr.shape)} {time.time()-t0:.0f}s", flush=True)
    for fam, fname in enumerate(C.FAMILIES):
        sel = {p: np.nonzero(v & (tr["fam"] == fam))[0] for p, v in part.items()}
        mask = digitless(fam, ph, pw) if variant == "C" else family_mask(fam, ph, pw); space = GSpace(mask).to(dev)
        Ff, tf, Fv, tv = Ftr[sel["fit"]], Ptr[sel["fit"]], Ftr[sel["val"]], Ptr[sel["val"]]
        pca = FA.PCAAppearance(FA.aligned_patches(space, Ff, tf)).to(dev)
        fit = make_fit(feat, space, pca)
        for q in fit.app.parameters():
            q.requires_grad_(False)
        torch.manual_seed(k)
        opt = torch.optim.Adam(fit.reg.parameters(), lr=1e-4); warm = 200
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, STEPS) / STEPS)))
        g = torch.Generator(device=dev).manual_seed(k); gv = torch.Generator(device=dev).manual_seed(1234)
        iv = torch.arange(4 * len(Fv), device=dev) % len(Fv); p0v = perturb_pose(tv[iv], gv, *FA.PERT_TRAIN)
        Tn = 10; wt = torch.arange(1, Tn + 1, device=dev, dtype=torch.float32); wt = wt / wt.sum()
        best = None; t1 = time.time(); hist = []
        for it in range(1, STEPS + 1):
            b = torch.randint(len(Ff), (64,), generator=g, device=dev)
            Fb, tb = Ff[b], tf[b]; p = perturb_pose(tb, g, *FA.PERT_TRAIN)
            opt.zero_grad(set_to_none=True)
            L_fp = fit.predict(Fb, tb).pow(2).sum(1).mean(); Lb = 0.0
            for t in range(Tn):
                p, _ = fit.step(Fb, p); Lb = Lb + wt[t] * FA.pose_error(p, tb).pow(2).sum(1).mean()
            (Lb + L_fp).backward(); torch.nn.utils.clip_grad_norm_(fit.reg.parameters(), 1.0); opt.step(); sched.step()
            if it % 250 == 0 or it == STEPS:
                with torch.no_grad():
                    r = FA.run_dyn(fit, Fv[iv], p0v, 100)
                    v10, v100 = float(box_iou(r[10], tv[iv]).mean()), float(box_iou(r[100], tv[iv]).mean())
                hist.append((it, float(Lb.detach()), v10, v100))
                if best is None or v10 > best[0]:
                    best = (v10, it, {k_: t_.detach().clone() for k_, t_ in fit.reg.state_dict().items()})
        ck["families"][fname] = dict(mask=mask, pca=pca.state_dict(), pca_shape=pca.shape, reg=best[2])
        log["families"][fname] = dict(n_fit=len(Ff), n_val=len(Fv), mask_px=int(mask.sum()), best_it=best[1], val_iou10=best[0],
                                      sec=time.time() - t1, hist=hist,
                                      fit_classes=sorted(set(int(c) for c in tr["cls"][sel["fit"]])))
        print(f"  {fname}: fit {len(Ff)} val {len(Fv)} mask {int(mask.sum())} px best it {best[1]} val IoU@10 {best[0]:.3f} {time.time()-t1:.0f}s", flush=True)
    torch.save(ck, os.path.join(out, "templates.pt")); json.dump(log, open(os.path.join(out, "fit_log.json"), "w"), indent=1)


def load_fits(feat, ck):
    fits = []
    for fname in C.FAMILIES:
        f = ck["families"][fname]; space = GSpace(f["mask"]).to(dev)
        pca = FA.PCAAppearance(torch.randn(f["pca"]["ev"].shape[0], *f["pca_shape"], device=dev)); pca.load_state_dict(f["pca"]); pca.to(dev)
        fit = make_fit(feat, space, pca); fit.reg.load_state_dict(f["reg"]); fit.eval(); fits.append(fit)
    return fits


def evaluate(feat, variant, k, src=None):
    """src: optional path of an existing all-class template file (reference A from the family study)."""
    ED = os.path.join(HERE, os.environ.get("NOVEL_EVAL", "eval")); os.makedirs(ED, exist_ok=True); outp = os.path.join(ED, f"{feat}_{variant}_k{k}.csv")
    if os.path.exists(outp):
        return
    ck = torch.load(src or os.path.join(HERE, os.environ.get("NOVEL_RUNS", "runs"), f"{feat}_{variant}", f"k{k}", "templates.pt"), weights_only=False)
    fits = load_fits(feat, ck)
    tr = np.load(os.path.join(CROPS, "gt_crops_train.npz")); te = np.load(os.path.join(CROPS, "gt_crops_val.npz"))
    ho_te = np.isin(te["cls"], HOLDOUT); ho_tr = np.isin(tr["cls"], HOLDOUT)
    sets = {"seen_test": (te, ~ho_te), "unseen_test": (te, ho_te)}
    if variant != "A":
        sets["unseen_train"] = (tr, ho_tr)
    rows = []
    for sname, (d, m) in sets.items():
        idx_all = np.nonzero(m)[0]
        F_all = inputs(feat, k, ck, d["images"][idx_all]); P_all = to_pose(d["box"][idx_all]).to(dev); fam_all = d["fam"][idx_all]
        for q, fname in enumerate(C.FAMILIES):
            sel = np.nonzero(fam_all == q)[0]
            if not len(sel):
                continue
            Fm, tgt, n, fit = F_all[sel], P_all[sel], len(sel), fits[q]
            for cond, pert in PERTS.items():
                gg = torch.Generator(device=dev).manual_seed(777)
                idx = torch.arange(n * 8, device=dev) % n; p0 = perturb_pose(tgt[idx], gg, *pert)
                r10, r100 = [], []
                with torch.no_grad():
                    for a in range(0, len(idx), 1024):
                        ii, p = idx[a:a + 1024], p0[a:a + 1024]
                        for t in range(1, 101):
                            p, _ = fit.step(Fm[ii], p)
                            if t == 10:
                                r10.append(p)
                        r100.append(p)
                p10, p100 = torch.cat(r10), torch.cat(r100); drift = FA.pose_error(p100, p10).norm(dim=1)
                for t, p in ((10, p10), (100, p100)):
                    iou = box_iou(p, tgt[idx]); e = FA.pose_error(p, tgt[idx])
                    rows.append(dict(feat=feat, variant=variant, split=k, set=sname, family=fname, cond=cond, step=t, n_signs=n,
                                     succ=float((iou >= 0.8).float().mean()), iou=float(iou.mean()),
                                     center_err=float((e[:, 0] ** 2 + e[:, 1] ** 2).sqrt().median()), drift=float(drift.mean())))
        del F_all; torch.cuda.empty_cache()
    D = pd.DataFrame(rows); D.to_csv(outp, index=False)
    s = D[(D.cond == "dist_train") & (D.step == 10)]
    print(f"eval {feat} {variant} k{k}: " + " | ".join(f"{r.set}/{r.family} {r.succ:.3f}" for r in s.itertuples()), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "train":
        train(a[2], a[3], int(a[4]))
    else:
        evaluate(a[2], a[3], int(a[4]), a[5] if len(a) > 5 else None)
