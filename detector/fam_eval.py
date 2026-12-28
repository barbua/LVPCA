"""Section 5 fitting evaluation of the family fitters (round / white / yellow), one MC partition.

Usage: python fam_eval.py SPLIT CONFIG [CONFIG ...]     CONFIG in pix, dcl, dcnn, ycnn
  pix  : pixels, CNN BPTT                      tmpl30_pixel/k{k}/templates.pt
  dcl  : DINOv3 features, classic AAM (search) tmpl30/k{k}/templates_classic.pt
  dcnn : DINOv3 features, CNN BPTT             tmpl30/k{k}/templates.pt
  ycnn : YOLOv8s features, CNN BPTT            tmpl30_yolo/k{k}/templates.pt
Starts as LVPCA eval_aam.make_starts: per sign 8 from the training perturbation distribution (0.30, 0.25, 0.10) and
8 wide (0.5, 0.4, 0.15), seed 777; target = annotated box. 100 steps (classic: step-size search per step).
Metrics at steps 10 and 100: success (IoU >= 0.8), mean IoU, median center error (box sizes), mean drift
||e(p100, p10)||, median spectral radius of the pose Jacobian at step 100 (CNN fitters). Sets: test (MTSD val) and
held-out (partition held-out images). Writes fam_eval/sp{k}_{CONFIG}.csv.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import numpy as np, torch, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
split = int(sys.argv[1]); CONFIGS = sys.argv[2:]
os.environ.pop("TMPL30_TAG", None)
import tmpl30_common as C
sys.path.insert(0, C.LVPCA)
os.environ.pop("LVPCA_SPLIT", None); os.environ.pop("LVPCA_DATASET", None)
import feat_aam as FA
from aam_model import perturb_pose, box_iou
from tmpl30_space import Space

dev = "cuda"; PERTS = {"dist_train": (0.30, 0.25, 0.10), "dist_wide": (0.5, 0.4, 0.15)}
SRC = {"pix": ("tmpl30_pixel", "templates.pt", "pixel"), "dcl": ("tmpl30", "templates_classic.pt", "dinov3"),
       "dcnn": ("tmpl30", "templates.pt", "dinov3"), "ycnn": ("tmpl30_yolo" + os.environ.get("TMPL30_VER", ""), "templates.pt", "yolo")}


class GSpace(torch.nn.Module):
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


def load_fits(ck, kind):
    fits = []
    for fname in C.FAMILIES:
        f = ck["families"][fname]
        space = (GSpace(f["mask"]) if kind == "pix" else Space(f["mask"])).to(dev)
        pca = FA.PCAAppearance(torch.randn(f["pca"]["ev"].shape[0], *f["pca_shape"], device=dev)); pca.load_state_dict(f["pca"]); pca.to(dev)
        fit = FA.FeatFitter(space, pca, "linear" if kind == "dcl" else "cnn").to(dev)
        if kind == "pix":
            fit.reg = FA.FeatRegressor(C=3, ph=space.ph, pw=space.pw).to(dev)
        fit.reg.load_state_dict(f["reg"]); fit.eval(); fits.append(fit)
    return fits


def features(kind, ck, imgs):
    if kind == "pix":
        return torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).half() / 255
    os.environ["TMPL30_FEAT"] = "yolo" if kind == "ycnn" else "dinov3"
    import importlib, tmpl30_yolo; importlib.reload(tmpl30_yolo)
    fe = tmpl30_yolo.make_front(split, dev); mu, W = ck["chan_mean"].to(dev), ck["chan_W"].to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 48):
            I = torch.from_numpy(imgs[i:i + 48]).to(dev).permute(0, 3, 1, 2).float() / 255
            out.append(torch.einsum("bchw,kc->bkhw", fe(I).float() - mu[None, :, None, None], W).half())
    del fe; torch.cuda.empty_cache()
    return torch.cat(out)


def rho_pose(fit, Fm, p, idx, bs=256):
    out = []
    for i in range(0, len(p), bs):
        ps = p[i:i + bs].detach(); z = torch.zeros_like(ps, requires_grad=True)
        y = FA.phi(fit, Fm[idx[i:i + bs]], ps, z)
        J = torch.stack([torch.autograd.grad(y[:, j].sum(), z, retain_graph=True)[0] for j in range(4)], 1)
        out.append(torch.linalg.eigvals(J).abs().max(1).values.detach())
    return torch.cat(out)


def run(fit, kind, Fm, idx, p0, chunk=1024):
    srch = FA.ClassicSearch(fit) if kind == "dcl" else None; r10, r100 = [], []
    for a in range(0, len(idx), chunk):
        ii, p = idx[a:a + chunk], p0[a:a + chunk]
        with torch.no_grad():
            for t in range(1, 101):
                p, _ = (srch.step(Fm[ii], p) if srch else fit.step(Fm[ii], p))
                if t == 10:
                    r10.append(p)
        r100.append(p)
    return torch.cat(r10), torch.cat(r100)


def main():
    tr = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_train.npz")); te = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_val.npz"))
    k_ho = set(pd.read_csv(os.path.join(C.MC, "splits", f"allsl_seed{split}", "heldout.csv")).key)
    ho = np.array([k in k_ho for k in tr["key"]])
    sets = {"test": (te["images"], te["box"], te["fam"]), "heldout": (tr["images"][ho], tr["box"][ho], tr["fam"][ho])}
    os.makedirs(os.path.join(HERE, "fam_eval"), exist_ok=True)
    for cfg in CONFIGS:
        root, fn, _ = SRC[cfg]; ck = torch.load(os.path.join(HERE, root, f"k{split}", fn), weights_only=False)
        fits = load_fits(ck, cfg); rows = []
        for sname, (imgs, box, fam) in sets.items():
            Fm_all = features(cfg, ck, imgs); P_all = to_pose(box).to(dev)
            for q, fname in enumerate(C.FAMILIES):
                sel = np.nonzero(fam == q)[0]
                if not len(sel):
                    continue
                Fm, tgt = Fm_all[sel], P_all[sel]; n = len(sel); fit = fits[q]
                for cond, pert in PERTS.items():
                    g = torch.Generator(device=dev).manual_seed(777)
                    idx = torch.arange(n * 8, device=dev) % n; p0 = perturb_pose(tgt[idx], g, *pert)
                    p10, p100 = run(fit, cfg, Fm, idx, p0)
                    drift = FA.pose_error(p100, p10).norm(dim=1)
                    rho = rho_pose(fit, Fm, p100, idx) if cfg != "dcl" else torch.full((len(idx),), float("nan"), device=dev)
                    for t, p in ((10, p10), (100, p100)):
                        iou = box_iou(p, tgt[idx]); e = FA.pose_error(p, tgt[idx])
                        rows.append(dict(config=cfg, split=split, set=sname, family=fname, cond=cond, step=t, n_signs=n, n=len(idx),
                                         succ=float((iou >= 0.8).float().mean()), iou=float(iou.mean()),
                                         center_err=float((e[:, 0] ** 2 + e[:, 1] ** 2).sqrt().median()),
                                         drift=float(drift.mean()), rho=float(rho.nanmedian()) if cfg != "dcl" else float("nan")))
            del Fm_all; torch.cuda.empty_cache()
        D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, "fam_eval", f"sp{split}_{cfg}{os.environ.get('TMPL30_VER', '')}.csv"), index=False)
        s = D[(D.set == "test")]
        print(cfg, "test:", " | ".join(f"{f} s10 {g[(g.cond=='dist_train')&(g.step==10)].succ.iloc[0]:.3f} s100 {g[(g.cond=='dist_train')&(g.step==100)].succ.iloc[0]:.3f} "
                                        f"wide {g[(g.cond=='dist_wide')&(g.step==100)].succ.iloc[0]:.3f}" for f, g in s.groupby("family")), flush=True)


if __name__ == "__main__":
    main()
