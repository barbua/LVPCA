"""Additional fitters for the three sign families (round / white / yellow) of the detector, per MC partition.

Usage: python fam_fit.py SPLIT --mode pixel|classic [--steps 3000]
  pixel   : CNN fitter trained by BPTT on pixels: the RGB 160-px crop (no feature extractor, no channel PCA), sampled on
            the 51x48 pixel-patch grid with the family mask, per-sample per-channel normalization, 20-component PCA with
            projected appearance; same recipe as tmpl30_train.py (PERT_TRAIN starts, T=10, 3000 steps, bs 64, lr 1e-4,
            warm-up 200, cosine, clip 1, fixed-point term, selection by inner-val IoU@10). -> tmpl30_pixel/k{k}/templates.pt
  classic : classic AAM (ridge regression of the pose correction on the projected residual, step search) on the DINOv3
            features, reusing the channel PCA and family appearance PCAs of tmpl30/k{k}/templates.pt; perturbation range
            (small / train) and ridge chosen on the inner val by IoU after 20 search steps (feat_aam.train_classic recipe).
            -> tmpl30/k{k}/templates_classic.pt
Data split as tmpl30_train.py (fit / inner val / held-out from the MC partition; test = MTSD val).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, math, time
import numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MODE = sys.argv[sys.argv.index("--mode") + 1]
os.environ["TMPL30_FEAT"] = "dinov3"; os.environ.pop("TMPL30_TAG", None)
import tmpl30_common as C
sys.path.insert(0, C.LVPCA)
os.environ.pop("LVPCA_SPLIT", None); os.environ.pop("LVPCA_DATASET", None)
import feat_aam as FA
from aam_model import perturb_pose, box_iou
from photometric_pca import sign_mask

dev = "cuda"; split = int(sys.argv[1])
STEPS = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 3000


class GSpace(torch.nn.Module):
    """FeatSpace on an arbitrary grid (mask shape), same sampling and normalization as feat_aam."""
    def __init__(self, mask):
        super().__init__()
        mask = np.asarray(mask, bool); ph, pw = mask.shape
        self.register_buffer("mask", torch.tensor(mask))
        iy, ix = np.nonzero(mask)
        self.register_buffer("u", torch.tensor((ix + 0.5) / pw - 0.5, dtype=torch.float32))
        self.register_buffer("v", torch.tensor((iy + 0.5) / ph - 0.5, dtype=torch.float32))
        self.ph, self.pw, self.P, self.margin = ph, pw, int(mask.sum()), 0.0
    sample = FA.FeatSpace.sample
    normalize = staticmethod(FA.FeatSpace.normalize)
    to_image = FA.FeatSpace.to_image


def family_mask(fam, ph, pw):
    return sign_mask(ph, pw, shape="ellipse") if fam == 0 else np.ones((ph, pw), bool)


def to_pose(box):
    b = torch.as_tensor(box, dtype=torch.float32)
    return torch.stack([b[:, 0], b[:, 1], b[:, 2].log(), b[:, 3].log()], 1)


def partitions(tr):
    sdir = os.path.join(C.MC, "splits", f"allsl_seed{split}")
    k_tr = set(pd.read_csv(os.path.join(sdir, "train.csv")).key); k_ho = set(pd.read_csv(os.path.join(sdir, "heldout.csv")).key)
    rng = np.random.default_rng(split); imgs_tr = np.array(sorted(k_tr)); rng.shuffle(imgs_tr)
    k_val = set(imgs_tr[: int(round(0.1 * len(imgs_tr)))]); keys = tr["key"]
    return {"fit": np.array([k in k_tr and k not in k_val for k in keys]), "val": np.array([k in k_val for k in keys]),
            "heldout": np.array([k in k_ho for k in keys])}


def train_pixel(tr, part):
    Ftr = torch.from_numpy(tr["images"]).to(dev).permute(0, 3, 1, 2).half() / 255          # (N,3,160,160)
    Ptr = to_pose(tr["box"]).to(dev)
    ck = {"split": split, "mode": "pixel", "families": {}}; log = {"split": split, "families": {}}
    for fam, fname in enumerate(C.FAMILIES):
        sel = {p: np.nonzero(v & (tr["fam"] == fam))[0] for p, v in part.items()}
        mask = family_mask(fam, 51, 48); space = GSpace(mask).to(dev)
        Ff, tf, Fv, tv = Ftr[sel["fit"]], Ptr[sel["fit"]], Ftr[sel["val"]], Ptr[sel["val"]]
        pca = FA.PCAAppearance(FA.aligned_patches(space, Ff, tf)).to(dev)
        fit = FA.FeatFitter(space, pca, "cnn").to(dev)
        fit.reg = FA.FeatRegressor(C=3, ph=51, pw=48).to(dev)
        for q in fit.app.parameters():
            q.requires_grad_(False)
        torch.manual_seed(split)
        opt = torch.optim.Adam(fit.reg.parameters(), lr=1e-4); warm = 200
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, STEPS) / STEPS)))
        g = torch.Generator(device=dev).manual_seed(split); gv = torch.Generator(device=dev).manual_seed(1234)
        iv = torch.arange(4 * len(Fv), device=dev) % len(Fv); p0v = perturb_pose(tv[iv], gv, *FA.PERT_TRAIN)
        Tn = 10; wt = torch.arange(1, Tn + 1, device=dev, dtype=torch.float32); wt = wt / wt.sum()
        best = None; t1 = time.time(); hist = []
        for it in range(1, STEPS + 1):
            b = torch.randint(len(Ff), (64,), generator=g, device=dev)
            Fb, tb = Ff[b], tf[b]; p = perturb_pose(tb, g, *FA.PERT_TRAIN)
            opt.zero_grad(set_to_none=True)
            L_fp = fit.predict(Fb, tb).pow(2).sum(1).mean(); L = 0.0
            for t in range(Tn):
                p, _ = fit.step(Fb, p); L = L + wt[t] * FA.pose_error(p, tb).pow(2).sum(1).mean()
            (L + L_fp).backward(); torch.nn.utils.clip_grad_norm_(fit.reg.parameters(), 1.0); opt.step(); sched.step()
            if it % 250 == 0 or it == STEPS:
                with torch.no_grad():
                    r = FA.run_dyn(fit, Fv[iv], p0v, 100)
                    v10, v100 = float(box_iou(r[10], tv[iv]).mean()), float(box_iou(r[100], tv[iv]).mean())
                hist.append((it, float(L.detach()), v10, v100))
                if best is None or v10 > best[0]:
                    best = (v10, it, {k_: t_.detach().clone() for k_, t_ in fit.reg.state_dict().items()})
        ck["families"][fname] = dict(mask=mask, pca=pca.state_dict(), pca_shape=pca.shape, reg=best[2])
        log["families"][fname] = dict(n_fit=len(Ff), n_val=len(Fv), best_it=best[1], val_iou10=best[0], sec=time.time() - t1, hist=hist)
        print(f"pixel {fname}: fit {len(Ff)} val {len(Fv)} best it {best[1]} val IoU@10 {best[0]:.3f} | {time.time()-t1:.0f}s", flush=True)
    out = os.path.join(HERE, "tmpl30_pixel", f"k{split}"); os.makedirs(out, exist_ok=True)
    torch.save(ck, os.path.join(out, "templates.pt")); json.dump(log, open(os.path.join(out, "fit_log.json"), "w"), indent=1)


def train_classic(tr, part):
    from tmpl30_yolo import make_front
    from tmpl30_space import Space
    base = torch.load(os.path.join(HERE, "tmpl30", f"k{split}", "templates.pt"), weights_only=False)
    mu, W = base["chan_mean"].to(dev), base["chan_W"].to(dev); fe = make_front(split, dev)
    sel_all = np.nonzero(part["fit"] | part["val"])[0]
    Fall = {}
    with torch.no_grad():
        for i in range(0, len(sel_all), 48):
            ii = sel_all[i:i + 48]
            I = torch.from_numpy(tr["images"][ii]).to(dev).permute(0, 3, 1, 2).float() / 255
            F_ = torch.einsum("bchw,kc->bkhw", fe(I).float() - mu[None, :, None, None], W).half()
            for j, k in enumerate(ii):
                Fall[int(k)] = F_[j]
    Ptr = to_pose(tr["box"]).to(dev)
    ck = {"split": split, "mode": "classic", "chan_mean": base["chan_mean"], "chan_W": base["chan_W"], "families": {}}; log = {"split": split, "families": {}}
    for fam, fname in enumerate(C.FAMILIES):
        sel = {p: np.nonzero(v & (tr["fam"] == fam))[0] for p, v in part.items()}
        Ff = torch.stack([Fall[int(k)] for k in sel["fit"]]); tf = Ptr[sel["fit"]]
        Fv = torch.stack([Fall[int(k)] for k in sel["val"]]); tv = Ptr[sel["val"]]
        f0 = base["families"][fname]; space = Space(f0["mask"]).to(dev)
        pca = FA.PCAAppearance(torch.randn(f0["pca"]["ev"].shape[0], *f0["pca_shape"], device=dev)); pca.load_state_dict(f0["pca"]); pca.to(dev)
        fit = FA.FeatFitter(space, pca, "linear").to(dev)
        g = torch.Generator(device=dev).manual_seed(split); gv = torch.Generator(device=dev).manual_seed(1234)
        iv = torch.arange(4 * len(Fv), device=dev) % len(Fv); p0v = perturb_pose(tv[iv], gv, *FA.PERT_TRAIN)
        best = None; t1 = time.time()
        with torch.no_grad():
            for pert_name, pert in [("small", FA.PERT_SMALL), ("train", FA.PERT_TRAIN)]:
                G = XtY = None; xs = ys = 0; n = 0
                for _ in range(20):
                    for c0 in range(0, len(Ff), 256):
                        Fb, tb = Ff[c0:c0 + 256], tf[c0:c0 + 256]; p0 = perturb_pose(tb, g, *pert)
                        X = fit.residual(Fb, p0).reshape(len(Fb), -1).double(); Y = FA.pose_correction(p0, tb).double()
                        G = X.T @ X if G is None else G + X.T @ X; XtY = X.T @ Y if XtY is None else XtY + X.T @ Y
                        xs = xs + X.sum(0); ys = ys + Y.sum(0); n += len(X)
                xm, ym = xs / n, ys / n
                G = (G - n * torch.outer(xm, xm)).float(); XtY = (XtY - n * torch.outer(xm, ym)).float()
                trc = torch.trace(G) / G.shape[0]; I_ = torch.eye(G.shape[0], device=dev)
                for lam in [1e-2, 1e-1, 1.0, 10.0, 100.0]:
                    A = torch.linalg.solve(G + lam * trc * I_, XtY)
                    fit.reg.lin.weight.copy_(A.T); fit.reg.lin.bias.copy_((ym - xm.double() @ A.double()).float())
                    srch = FA.ClassicSearch(fit); p = p0v
                    for _ in range(20):
                        p, _ = srch.step(Fv[iv], p)
                    iou = box_iou(p, tv[iv]); vi = float(iou.mean())
                    print(f"classic {fname} pert={pert_name} lam={lam:g}: val IoU@20 {vi:.3f} succ {float((iou >= 0.8).float().mean()):.3f}", flush=True)
                    if best is None or vi > best[0]:
                        best = (vi, pert_name, lam, {k: v.detach().clone() for k, v in fit.reg.state_dict().items()})
                del G, I_
        ck["families"][fname] = dict(mask=f0["mask"], pca=f0["pca"], pca_shape=f0["pca_shape"], reg=best[3])
        log["families"][fname] = dict(n_fit=len(Ff), n_val=len(Fv), val_iou20=best[0], pert=best[1], lam=best[2], sec=time.time() - t1)
        print(f"classic {fname}: best pert {best[1]} lam {best[2]:g} val IoU@20 {best[0]:.3f} | {time.time()-t1:.0f}s", flush=True)
    torch.save(ck, os.path.join(HERE, "tmpl30", f"k{split}", "templates_classic.pt"))
    json.dump(log, open(os.path.join(HERE, "tmpl30", f"k{split}", "fit_log_classic.json"), "w"), indent=1)


if __name__ == "__main__":
    tr = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_train.npz"))
    part = partitions(tr)
    print("parts", {p: int(v.sum()) for p, v in part.items()}, flush=True)
    (train_pixel if MODE == "pixel" else train_classic)(tr, part)
