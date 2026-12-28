"""Evaluate AAM fitters on the held-out test signs (MTSD val split) from local perturbations.

Start sets (identical for every method; fixed seeds):
  dist_train  8 random starts/sign from the training distribution (t 0.3, s 25%, aspect 0.1)
  dist_wide   8 random starts/sign from a wider distribution   (t 0.5, s 40%, aspect 0.15)
  sweep_t     pure translation, radius 0..0.5 box sizes x 8 directions
  sweep_s     pure scale, factor 0.6..1.6
Dynamics are iterated for 100 steps (10x the BPTT horizon). Metrics vs the LS target
(the least-squares optimum reached from the annotation) and vs the raw annotation.
Outputs: outputs/aam_eval.csv (summary rows), outputs/aam_eval_curves.npz (per-step curves).

    python eval_aam.py
"""
import glob, math, os, time
import numpy as np
import pandas as pd
import torch
from aam_model import AAM, OUT, load_split, box_iou, ls_fit
import splits
from train_aam import (RUNS, make_reg, load_targets, step, classic_fit, phi, perturb_pose, PERT, zdim, is_proj)
import torch.nn.functional as Fnn

STEPS = 100
REC = [0, 1, 2, 3, 5, 10, 20, 50, 100]
EXTRA = {"wide": (0.5, 0.4, 0.15)}


def blur(I, sig):
    if sig <= 0:
        return I
    k = int(3 * sig) * 2 + 1; x = torch.arange(k, device=I.device) - k // 2
    g = torch.exp(-x ** 2 / (2 * sig ** 2)); g = g / g.sum()
    Ib = Fnn.conv2d(Fnn.pad(I, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    return Fnn.conv2d(Fnn.pad(Ib, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)


def make_starts(aam, I, h, seed=777):
    """Returns dict name -> (sign index (N,), initial pose (N,4), condition value (N,))."""
    dev = I.device; n = len(I); out = {}
    for name, pert, reps in [("dist_train", PERT["train"], 8), ("dist_wide", EXTRA["wide"], 8)]:
        g = torch.Generator(device=dev).manual_seed(seed)
        idx = torch.arange(n * reps, device=dev) % n
        out[name] = (idx, perturb_pose(h[idx, :4], g, *pert), torch.zeros(len(idx), device=dev))
    radii = torch.linspace(0, 0.5, 11, device=dev); ang = torch.arange(8, device=dev) * math.pi / 4
    R, A, S = torch.meshgrid(radii, ang, torch.arange(n, device=dev, dtype=torch.float32), indexing="ij")
    R, A, S = R.reshape(-1), A.reshape(-1), S.reshape(-1).long()
    p = h[S, :4].clone(); p[:, 0] += R * torch.cos(A) * p[:, 2].exp(); p[:, 1] += R * torch.sin(A) * p[:, 3].exp()
    out["sweep_t"] = (S, p, R)
    fac = torch.exp(torch.linspace(math.log(0.6), math.log(1.6), 11, device=dev))
    F_, S = torch.meshgrid(fac, torch.arange(n, device=dev, dtype=torch.float32), indexing="ij")
    F_, S = F_.reshape(-1), S.reshape(-1).long()
    p = h[S, :4].clone(); p[:, 2] += F_.log(); p[:, 3] += F_.log()
    out["sweep_s"] = (S, p, F_)
    return out


@torch.no_grad()
def iterate(aam, reg, I, h0, steps=STEPS, search=False):
    """Returns list of states at REC steps and the per-step mean |d| (weighted norm)."""
    h = h0; rec = {0: h0}; dn = []; dp = []
    for t in range(1, steps + 1):
        if search:
            h_new = classic_fit(aam, reg, I, h, 1)
            d = aam.correction(h, h_new)
        else:
            h_new, d = step(aam, reg, I, h)
        dn.append(d.norm(dim=1)); dp.append(d[:, :4].norm(dim=1)); h = h_new
        if t in REC:
            rec[t] = h
    return rec, torch.stack(dn, 1), torch.stack(dp, 1)


def chunked_metrics(aam, I, idx, h, hl, hg, bs=2048):
    """metrics() over start chunks, gathering I[idx] per chunk (the full gather is ~16 GB for big sweeps)."""
    parts = [metrics(aam, I[idx[a:a + bs]], h[a:a + bs], hl[a:a + bs], hg[a:a + bs]) for a in range(0, len(h), bs)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def spectral_radius(aam, reg, I, h_star, bs=256, idx=None):
    """Spectral radius of the Jacobian of z -> correction(h*, F(h* (+) z)) at z = 0, per sample.
    idx: optional sign index per sample (I is then indexed per chunk)."""
    out = []
    for i in range(0, len(h_star), bs):
        hs = h_star[i:i + bs].detach(); Ii = I[idx[i:i + bs]] if idx is not None else I[i:i + bs]
        z = torch.zeros_like(hs, requires_grad=True)
        z = hs.new_zeros(len(hs), zdim(aam, reg), requires_grad=True)
        y = phi(aam, reg, Ii, hs, z)
        rows = [torch.autograd.grad(y[:, j].sum(), z, retain_graph=True)[0] for j in range(y.shape[1])]
        J = torch.stack(rows, 1)                                    # (B, D, D)
        out.append(torch.linalg.eigvals(J).abs().max(1).values.detach())
    return torch.cat(out)


MEDIAN = ("center_err", "scale_err", "rmse")


def agg(m):
    """Mean for rates/IoU; median for error magnitudes (robust to diverged fits)."""
    return {k: float(v.median() if k in MEDIAN else v.mean()) for k, v in m.items()}


def metrics(aam, I, h, h_ls, h_gt):
    iou = box_iou(h[:, :4], h_ls[:, :4]); iou_gt = box_iou(h[:, :4], h_gt[:, :4])
    e = aam.error(h, h_ls)
    cen = torch.sqrt(e[:, 0] ** 2 + e[:, 1] ** 2); sc = (e[:, 2] + e[:, 3]).abs() / 2
    rm = aam.energy(I, h).clamp_min(0).sqrt() * 255
    return dict(iou=iou, succ=(iou >= 0.8).float(), iou_ann=iou_gt, succ_ann=(iou_gt >= 0.8).float(),
                center_err=cen, scale_err=sc, rmse=rm)


def evaluate_method(aam, name, reg, I, h_ls, h_gt, S, search=False, chunk=1024):
    rows, curves = [], {}
    for cond, (idx, p0, val) in S.items():
        recs = {t: [] for t in REC}; dns = []; dps = []
        for i in range(0, len(idx), chunk):
            ii = idx[i:i + chunk]
            h0 = aam.init_state(I[ii], p0[i:i + chunk])
            if is_proj(reg):
                h0 = aam.complete(I[ii], h0[:, :4])
            rec, dn, dp = iterate(aam, reg, I[ii], h0, search=search)
            for t in REC:
                recs[t].append(rec[t])
            dns.append(dn); dps.append(dp)
        recs = {t: torch.cat(v) for t, v in recs.items()}; dn = torch.cat(dns); dpo = torch.cat(dps)
        hl, hg = h_ls[idx], h_gt[idx]
        per_t = {t: chunked_metrics(aam, I, idx, recs[t], hl, hg) for t in REC}
        curves[cond] = dict(iou=np.stack([per_t[t]["iou"].cpu().numpy() for t in REC]),
                            dnorm=dn.cpu().numpy().mean(0), dnorm_pose=dpo.cpu().numpy().mean(0), val=val.cpu().numpy())
        drift = aam.error(recs[100], recs[10])[:, :4].norm(dim=1)
        rho = spectral_radius(aam, reg, I, recs[100], idx=idx) if not search else torch.full((len(idx),), float("nan"), device=I.device)
        for t in [10, 100]:
            m = per_t[t]
            row = dict(method=name, cond=cond, step=t, n=len(idx),
                       **agg(m),
                       dnorm=float(dn[:, t - 1].mean()), dnorm_median=float(dn[:, t - 1].median()),
                       dnorm_pose=float(dpo[:, t - 1].mean()),
                       drift_10_100=float(drift.mean()), rho_median=float(rho.median()),
                       frac_rho_lt1=float((rho < 1).float().mean()))
            rows.append(row)
        # condition-resolved success curves (sweeps)
        if cond.startswith("sweep"):
            for v in torch.unique(val):
                msk = val == v
                for t in [10, 100]:
                    rows.append(dict(method=name, cond=f"{cond}@{float(v):.3f}", step=t, n=int(msk.sum()),
                                     iou=float(per_t[t]["iou"][msk].mean()), succ=float(per_t[t]["succ"][msk].mean())))
    return rows, curves


def evaluate_ls(aam, I, h_ls, h_gt, S, chunk=1024):
    rows, curves = [], {}
    for cond, (idx, p0, val) in S.items():
        outs = []
        for i in range(0, len(idx), chunk):
            ii = idx[i:i + chunk]; h = aam.init_state(I[ii], p0[i:i + chunk])
            for sg in [4, 2, 1, 0]:
                h = ls_fit(aam, blur(I[ii], sg), h, iters=60, prior=1.0)
            outs.append(h)
        h = torch.cat(outs); m = metrics(aam, I[idx], h, h_ls[idx], h_gt[idx])
        rows.append(dict(method="ls_reference", cond=cond, step=240, n=len(idx), **agg(m)))
        if cond.startswith("sweep"):
            for v in torch.unique(val):
                msk = val == v
                rows.append(dict(method="ls_reference", cond=f"{cond}@{float(v):.3f}", step=240, n=int(msk.sum()),
                                 iou=float(m["iou"][msk].mean()), succ=float(m["succ"][msk].mean())))
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*", help="glob over run names in outputs/aam_runs")
    ap.add_argument("--suffix", default="", help="output files aam_eval{suffix}.csv / aam_eval_curves{suffix}.npz")
    ap.add_argument("--no_ls", action="store_true")
    ap.add_argument("--sel100", default="", help="comma-separated globs of runs whose step-100-selected checkpoint is also evaluated")
    a = ap.parse_args(argv)
    t0 = time.time()
    aam = AAM(k=20)
    I, _ = load_split("test"); T = torch.load(splits.path("aam_targets.pt"))
    h_ls, h_gt = T["test"]["ls"].cuda(), T["test"]["gt"].cuda()
    S = make_starts(aam, I, h_ls)
    rows, curves = ([] if a.no_ls else evaluate_ls(aam, I, h_ls, h_gt, S)), {}
    print(f"ls reference done ({time.time() - t0:.0f}s)", flush=True)
    files = sorted({f for pat in a.pattern.split(",") for f in glob.glob(os.path.join(RUNS, pat + ".pt"))})
    for f in files:
        ck = torch.load(f); name = os.path.basename(f)[:-3]
        variants = [(name, ck["state_dict"])]
        import fnmatch
        if "state_dict_sel100" in ck and any(fnmatch.fnmatch(name, g) for g in a.sel100.split(",") if g):
            variants.append((name + "_sel100", ck["state_dict_sel100"]))
        for vname, sd in variants:
            reg = make_reg(ck["reg"], aam, ck.get("project", False)); reg.load_state_dict(sd); reg.eval()
            if ck["method"] == "classic":
                r, c = evaluate_method(aam, vname + "_search", reg, I, h_ls, h_gt, S, search=True); rows += r; curves[vname + "_search"] = c
                vname = vname + "_dynamics"
            r, c = evaluate_method(aam, vname, reg, I, h_ls, h_gt, S); rows += r; curves[vname] = c
            print(f"{vname} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"aam_eval{a.suffix}.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"aam_eval_curves{a.suffix}.npz"),
                        **{f"{m}|{c}|{k}": v for m, cc in curves.items() for c, d in cc.items() for k, v in d.items()})
    print(f"wrote aam_eval{a.suffix}.csv ({len(df)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
