"""Train the three family templates (round / white / yellow) for one MC partition.

Usage: python tmpl30_train.py SPLIT [--steps 3000] [--quick]
Data: tmpl30/gt_crops_{train,val}.npz (tmpl30_crops.py). MC partition k: splits/allsl_seed{k}/{train,heldout}.csv;
inner val = 10% of the MC train-k images (seed k), used for fitter model selection; test = MTSD val.
Per split: feature front end (tmpl30_yolo.make_front: DINOv3 stem+stage0, or with TMPL30_FEAT=yolo the trunk of the split-k proposal network) on the 2x-upsampled 160-px crops, channel PCA C->32 fitted on feature pixels inside
the fit-set boxes (all families); per family: 20-component PCA of normalized masked feature patches at the
annotation boxes (ellipse mask for round, full box for white / yellow) and a CNN BPTT pose fitter (LVPCA
feat_aam recipe: T=10, 3000 steps, bs 64, lr 1e-4, clip 1, warm-up 200, fixed-point term) trained to reach the
annotation box from PERT_TRAIN perturbations (or --pert t,s,asp; outputs suffixed by --tag). --jit: the pool also holds the
placement-jittered crops (tmpl30_jitcrops.py) and half of their starts are the placement box; extra evaluation
heldout_place / test_place (fits from the placement box). Writes tmpl30/k{k}/templates.pt and tmpl30/k{k}/fit_eval.json.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, math, time
import numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
sys.path.insert(0, C.LVPCA)
os.environ.pop("LVPCA_SPLIT", None); os.environ.pop("LVPCA_DATASET", None)
import feat_aam as FA
from aam_model import perturb_pose, box_iou
from photometric_pca import sign_mask

dev = "cuda"
split = int(sys.argv[1]); quick = "--quick" in sys.argv
STEPS = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else (300 if quick else 3000)
PERT = tuple(float(v) for v in sys.argv[sys.argv.index("--pert") + 1].split(",")) if "--pert" in sys.argv else FA.PERT_TRAIN   # (t_max, s_max, asp_max)
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
JIT = "--jit" in sys.argv          # add placement-jittered crops (tmpl30/jit_crops_*.npz); half of the starts = the placement box
OUT = os.path.join(HERE, C.ROOT, f"k{split}"); os.makedirs(OUT, exist_ok=True)
PH, PW, NCH, K = FA.PH, FA.PW, FA.NCH, FA.K


class Space(torch.nn.Module):
    """FeatSpace with an explicit mask (ellipse or full box); same sampling and normalization as feat_aam."""
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", torch.tensor(mask, dtype=torch.bool))
        iy, ix = np.nonzero(mask)
        self.register_buffer("u", torch.tensor((ix + 0.5) / PW - 0.5, dtype=torch.float32))
        self.register_buffer("v", torch.tensor((iy + 0.5) / PH - 0.5, dtype=torch.float32))
        self.ph, self.pw, self.P, self.margin = PH, PW, int(mask.sum()), 0.0

    sample = FA.FeatSpace.sample
    normalize = staticmethod(FA.FeatSpace.normalize)
    to_image = FA.FeatSpace.to_image


def family_mask(fam):
    return sign_mask(PH, PW, shape="ellipse") if fam == 0 else np.ones((PH, PW), bool)


def to_pose(box):            # [cx,cy,w,h] -> [cx,cy,lw,lh]
    b = torch.as_tensor(box, dtype=torch.float32)
    return torch.stack([b[:, 0], b[:, 1], b[:, 2].log(), b[:, 3].log()], 1)


@torch.no_grad()
def features(fe, imgs, bs=48):
    out = []
    for i in range(0, len(imgs), bs):
        I = torch.from_numpy(imgs[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255
        out.append(fe(I).half())
    return torch.cat(out)


def main():
    t0 = time.time()
    tr = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_train.npz")); te = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_val.npz"))
    sdir = os.path.join(C.MC, "splits", f"allsl_seed{split}")
    k_tr = set(pd.read_csv(os.path.join(sdir, "train.csv")).key); k_ho = set(pd.read_csv(os.path.join(sdir, "heldout.csv")).key)
    rng = np.random.default_rng(split); imgs_tr = np.array(sorted(k_tr)); rng.shuffle(imgs_tr)
    k_val = set(imgs_tr[: int(round(0.1 * len(imgs_tr)))])
    keys = tr["key"]
    part = {"fit": np.array([k in k_tr and k not in k_val for k in keys]), "val": np.array([k in k_val for k in keys]),
            "heldout": np.array([k in k_ho for k in keys])}
    if quick:
        for p in part:
            part[p] &= (np.arange(len(keys)) % 4 == 0)
    log = {"split": split, "n": {p: int(v.sum()) for p, v in part.items()}, "n_test": len(te["key"])}
    print("parts", log["n"], "test", len(te["key"]), flush=True)

    from tmpl30_yolo import make_front
    fe = make_front(split, dev)
    CIN = features(fe, tr["images"][:2]).shape[1]
    # channel PCA on fit-set feature pixels inside the annotation boxes (pass 1: Gram accumulation)
    idx_fit = np.nonzero(part["fit"])[0]
    G = torch.zeros(CIN, CIN, device=dev, dtype=torch.float64); s1 = torch.zeros(CIN, device=dev, dtype=torch.float64); n = 0
    for i in range(0, len(idx_fit), 48):
        ii = idx_fit[i:i + 48]
        Fm = features(fe, tr["images"][ii]).float()
        m = FA.box_pixel_mask(torch.as_tensor(tr["box"][ii], device=dev), Fm.shape[-1], stride=160.0 / Fm.shape[-1])
        X = Fm.permute(0, 2, 3, 1)[m].double(); G += X.T @ X; s1 += X.sum(0); n += len(X)
    mu = s1 / n; Cov = (G - n * torch.outer(mu, mu)) / (n - 1)
    ev, V = torch.linalg.eigh(Cov); order = ev.argsort(descending=True); ev, V = ev[order], V[:, order]
    W = V[:, :NCH].T.float().contiguous(); mu = mu.float()
    log["channel_pca_var"] = float(ev[:NCH].sum() / ev.sum())

    def proj_feats(imgs):
        out = []
        for i in range(0, len(imgs), 48):
            Fm = features(fe, imgs[i:i + 48]).float()
            out.append(torch.einsum("bchw,kc->bkhw", Fm - mu[None, :, None, None], W).half())
        return torch.cat(out)
    Ftr = proj_feats(tr["images"]); Fte = proj_feats(te["images"])
    Ptr, Pte = to_pose(tr["box"]).to(dev), to_pose(te["box"]).to(dev)
    jt = jv = None
    if JIT:
        jtr = np.load(os.path.join(HERE, C.JITDIR, "jit_crops_train.npz")); jte = np.load(os.path.join(HERE, C.JITDIR, "jit_crops_val.npz"))
        assert (jtr["key"] == tr["key"]).all() and (jte["key"] == te["key"]).all()
        NJ = jtr["images"].shape[1]
        jt = dict(F=proj_feats(jtr["images"].reshape(-1, C.S, C.S, 3)), t=to_pose(jtr["box"].reshape(-1, 4)).to(dev),
                  pl=to_pose(jtr["place"].reshape(-1, 4)).to(dev), sign=np.repeat(np.arange(len(tr["key"])), NJ))
        jv = dict(F=proj_feats(jte["images"].reshape(-1, C.S, C.S, 3)), t=to_pose(jte["box"].reshape(-1, 4)).to(dev),
                  pl=to_pose(jte["place"].reshape(-1, 4)).to(dev), sign=np.repeat(np.arange(len(te["key"])), NJ))
    print(f"features {tuple(Ftr.shape)} {time.time()-t0:.0f}s, channel var {log['channel_pca_var']:.3f}", flush=True)

    ck = {"split": split, "chan_mean": mu.cpu(), "chan_W": W.cpu(), "families": {}}
    log["families"] = {}
    for fam, fname in enumerate(C.FAMILIES):
        sel = {p: np.nonzero(v & (tr["fam"] == fam))[0] for p, v in part.items()}
        sel_te = np.nonzero(te["fam"] == fam)[0]
        space = Space(family_mask(fam)).to(dev)
        Ff, tf = Ftr[sel["fit"]], Ptr[sel["fit"]]
        Fv, tv = Ftr[sel["val"]], Ptr[sel["val"]]
        plf = tf.clone(); hasp = torch.zeros(len(Ff), dtype=torch.bool, device=dev)
        if JIT:                                                   # pool = centered crops + jittered placements of the same signs
            jf = np.nonzero(np.isin(jt["sign"], sel["fit"]))[0]; jvv = np.nonzero(np.isin(jt["sign"], sel["val"]))[0]
            Ff = torch.cat([Ff, jt["F"][jf]]); tf = torch.cat([tf, jt["t"][jf]]); plf = torch.cat([plf, jt["pl"][jf]])
            hasp = torch.cat([hasp, torch.ones(len(jf), dtype=torch.bool, device=dev)])
            Fvj, tvj, pvj = jt["F"][jvv], jt["t"][jvv], jt["pl"][jvv]
        pca = FA.PCAAppearance(FA.aligned_patches(space, Ff, tf)).to(dev)
        fit = FA.FeatFitter(space, pca, "cnn").to(dev)
        for q in fit.app.parameters():
            q.requires_grad_(False)
        torch.manual_seed(split)
        opt = torch.optim.Adam(fit.reg.parameters(), lr=1e-4); warm = 200
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, STEPS) / STEPS)))
        g = torch.Generator(device=dev).manual_seed(split); gv = torch.Generator(device=dev).manual_seed(1234)
        iv = torch.arange(4 * len(Fv), device=dev) % len(Fv); p0v = perturb_pose(tv[iv], gv, *PERT)
        Tn = 10; wt = torch.arange(1, Tn + 1, device=dev, dtype=torch.float32); wt = wt / wt.sum()
        best = None; t1 = time.time(); hist = []
        for it in range(1, STEPS + 1):
            b = torch.randint(len(Ff), (64,), generator=g, device=dev)
            Fb, tb = Ff[b], tf[b]; p = perturb_pose(tb, g, *PERT)
            if JIT:
                up = hasp[b] & (torch.rand(len(b), generator=g, device=dev) < 0.5); p = torch.where(up[:, None], plf[b], p)
            opt.zero_grad(set_to_none=True)
            L_fp = fit.predict(Fb, tb).pow(2).sum(1).mean(); L = 0.0
            for t in range(Tn):
                p, _ = fit.step(Fb, p); L = L + wt[t] * FA.pose_error(p, tb).pow(2).sum(1).mean()
            (L + L_fp).backward(); torch.nn.utils.clip_grad_norm_(fit.reg.parameters(), 1.0); opt.step(); sched.step()
            if it % 250 == 0 or it == STEPS:
                with torch.no_grad():
                    r = FA.run_dyn(fit, Fv[iv], p0v, 100)
                    v10, v100 = float(box_iou(r[10], tv[iv]).mean()), float(box_iou(r[100], tv[iv]).mean())
                    if JIT:                                       # selection: mean of perturbation-start and placement-start IoU@10
                        rj = FA.run_dyn(fit, Fvj, pvj, 10, rec=(10,)); v10 = 0.5 * (v10 + float(box_iou(rj[10], tvj).mean()))
                hist.append((it, float(L.detach()), v10, v100))
                if best is None or v10 > best[0]:
                    best = (v10, it, {k_: t_.detach().clone() for k_, t_ in fit.reg.state_dict().items()})
        fit.reg.load_state_dict(best[2]); fit.eval()
        # fitting evaluation from PERT_TRAIN perturbations of the annotation (held-out, test)
        ev_ = {}
        for nm, Fx, tx in (("heldout", Ftr[sel["heldout"]], Ptr[sel["heldout"]]), ("test", Fte[sel_te], Pte[sel_te])):
            if len(Fx) == 0:
                continue
            gg = torch.Generator(device=dev).manual_seed(777); ii = torch.arange(4 * len(Fx), device=dev) % len(Fx)
            p0 = perturb_pose(tx[ii], gg, *FA.PERT_TRAIN)
            with torch.no_grad():
                r = FA.run_dyn(fit, Fx[ii], p0, 100, rec=(10, 100)); E = fit.residual(Fx, tx).pow(2).mean((1, 2))
            iou0, iou10, iou100 = box_iou(p0, tx[ii]), box_iou(r[10], tx[ii]), box_iou(r[100], tx[ii])
            ev_[nm] = dict(n=len(Fx), iou_start=float(iou0.mean()), iou10=float(iou10.mean()), iou100=float(iou100.mean()),
                           succ10=float((iou10 >= 0.8).float().mean()), succ100=float((iou100 >= 0.8).float().mean()),
                           energy_at_gt=float(E.mean()))
        if JIT:                                                   # fits from the placement box in placement-jittered crops
            for nm, idx, J_ in (("heldout_place", sel["heldout"], jt), ("test_place", sel_te, jv)):
                jj = np.nonzero(np.isin(J_["sign"], idx))[0]
                if not len(jj):
                    continue
                with torch.no_grad():
                    r = FA.run_dyn(fit, J_["F"][jj], J_["pl"][jj], 100, rec=(10, 100))
                i0, i10, i100 = box_iou(J_["pl"][jj], J_["t"][jj]), box_iou(r[10], J_["t"][jj]), box_iou(r[100], J_["t"][jj])
                ev_[nm] = dict(n=len(jj), iou_start=float(i0.mean()), iou10=float(i10.mean()), iou100=float(i100.mean()),
                               succ10=float((i10 >= 0.8).float().mean()), succ100=float((i100 >= 0.8).float().mean()))
        log["families"][fname] = dict(n_fit=len(Ff), n_val=len(Fv), best_it=best[1], val_iou10=best[0], sec=time.time() - t1,
                                      unexplained_fit=float(((FA.aligned_patches(space, Ff, tf) - pca(FA.aligned_patches(space, Ff, tf))).pow(2).sum()
                                                             / FA.aligned_patches(space, Ff, tf).pow(2).sum())), hist=hist, eval=ev_)
        ck["families"][fname] = dict(mask=family_mask(fam), pca=pca.state_dict(), pca_shape=pca.shape, reg=fit.reg.state_dict())
        print(f"{fname}: fit {len(Ff)} val {len(Fv)} best it {best[1]} val IoU@10 {best[0]:.3f} | "
              + " ".join(f"{k_} succ@10/100 {v['succ10']:.3f}/{v['succ100']:.3f}" for k_, v in ev_.items()) + f" | {time.time()-t1:.0f}s", flush=True)
    ck["pert"] = PERT; ck["jit"] = JIT; log["jit"] = JIT
    torch.save(ck, os.path.join(OUT, "templates" + TAG + ("_quick" if quick else "") + ".pt"))
    log["pert"] = PERT
    json.dump(log, open(os.path.join(OUT, "fit_eval" + TAG + ("_quick" if quick else "") + ".json"), "w"), indent=1)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
