"""Evaluate feature-space fitters on the 116 test signs with the same seeded starts as eval_aam.py.
Output: outputs/feat_eval.csv, outputs/feat_eval_curves.npz (keys "<name>|<cond>|<iou|dnorm_pose>")."""
import glob, os, sys, time
import numpy as np
import pandas as pd
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from feat_aam import (OUT, RUNS, load_appearance_models, make_fitter, pose_error, phi, ClassicSearch)
from aam_model import AAM, load_split, box_iou
import splits
from eval_aam import make_starts, REC, MEDIAN


def rho_pose(fit, Fm, p, bs=256, idx=None):
    """idx: optional sign index per sample (gathers Fm per chunk instead of materializing Fm[idx])."""
    out = []
    for i in range(0, len(p), bs):
        ps = p[i:i + bs].detach(); z = torch.zeros_like(ps, requires_grad=True)
        y = phi(fit, Fm[idx[i:i + bs]] if idx is not None else Fm[i:i + bs], ps, z)
        J = torch.stack([torch.autograd.grad(y[:, j].sum(), z, retain_graph=True)[0] for j in range(4)], 1)
        out.append(torch.linalg.eigvals(J).abs().max(1).values.detach())
    return torch.cat(out)


def evaluate(fit, name, Ft, I, t_ls, t_gt, aam, S, chunk=1024):
    rows, curves = [], {}
    for cond, (idx, p0, val) in S.items():
        recs = {t: [] for t in REC}; dps = []
        for i in range(0, len(idx), chunk):
            ii = idx[i:i + chunk]; p = p0[i:i + chunk]; r = {0: p}; dp = []
            with torch.no_grad():
                for t in range(1, 101):
                    p, d = fit.step(Ft[ii], p); dp.append(d.norm(dim=1))
                    if t in REC:
                        r[t] = p
            for t in REC:
                recs[t].append(r[t])
            dps.append(torch.stack(dp, 1))
        recs = {t: torch.cat(v) for t, v in recs.items()}; dp = torch.cat(dps)
        tl, tg = t_ls[idx], t_gt[idx]
        def met(p, bs=2048):
            iou = box_iou(p, tl); ia = box_iou(p, tg); e = pose_error(p, tl)
            rm = []
            for a in range(0, len(p), bs):            # gather images per chunk (I[idx] is ~16 GB for big sweeps)
                Ii = I[idx[a:a + bs]]; h = aam.complete(Ii, p[a:a + bs])
                rm.append(aam.energy(Ii, h).clamp_min(0).sqrt() * 255)
            return dict(iou=iou, succ=(iou >= 0.8).float(), iou_ann=ia, succ_ann=(ia >= 0.8).float(),
                        center_err=(e[:, 0] ** 2 + e[:, 1] ** 2).sqrt(), scale_err=(e[:, 2] + e[:, 3]).abs() / 2,
                        rmse=torch.cat(rm))
        per_t = {t: met(recs[t]) for t in REC}
        curves[f"{name}|{cond}|iou"] = np.stack([per_t[t]["iou"].cpu().numpy() for t in REC])
        curves[f"{name}|{cond}|dnorm_pose"] = dp.cpu().numpy().mean(0)
        curves[f"{name}|{cond}|val"] = val.cpu().numpy()
        drift = pose_error(recs[100], recs[10]).norm(dim=1)
        rho = (rho_pose(fit, Ft, recs[100], idx=idx) if not isinstance(fit, ClassicSearch)
               else torch.full((len(idx),), float("nan"), device=Ft.device))
        for t in [10, 100]:
            m = per_t[t]
            rows.append(dict(method=name, cond=cond, step=t, n=len(idx),
                             **{k: float(v.median() if k in MEDIAN else v.mean()) for k, v in m.items()},
                             dnorm_pose=float(dp[:, t - 1].mean()), drift_10_100=float(drift.mean()),
                             rho_median=float(rho.median()), frac_rho_lt1=float((rho < 1).float().mean())))
        if cond.startswith("sweep"):
            for v in torch.unique(val):
                msk = val == v
                for t in [10, 100]:
                    rows.append(dict(method=name, cond=f"{cond}@{float(v):.3f}", step=t, n=int(msk.sum()),
                                     iou=float(per_t[t]["iou"][msk].mean()), succ=float(per_t[t]["succ"][msk].mean())))
    return rows, curves


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*", help="glob over feat_runs/*.pt; results are merged into feat_eval.csv")
    a = ap.parse_args(argv)
    t0 = time.time()
    D, space, pca, ae = load_appearance_models()
    aam = AAM(k=20); I, _ = load_split("test")
    T = torch.load(splits.path("aam_targets.pt"))
    t_ls, t_gt = T["test"]["ls"].cuda()[:, :4], T["test"]["gt"].cuda()[:, :4]
    Ft = D["test"][0]
    S = make_starts(aam, I, T["test"]["ls"].cuda())
    rows, curves = [], {}
    for f in sorted(glob.glob(os.path.join(RUNS, a.pattern + ".pt"))):
        ck = torch.load(f); base = "feat_" + os.path.basename(f)[:-3]; reg = ck.get("reg", "cnn")
        variants = [(base, ck["state_dict"])] + ([(base + "_sel100", ck["state_dict_sel100"])] if "ftbptt" in base else [])
        for name, sd in variants:
            fit = make_fitter(ck["app"], space, pca, ae, reg); fit.reg.load_state_dict(sd); fit.eval()
            if ck["method"] == "classic":    # the classic AAM: step-size search, plus the plain dynamics for reference
                todo = [(name + "_search", ClassicSearch(fit)), (name + "_dynamics", fit)]
            else:
                todo = [(name, fit)]
            for nm, ft in todo:
                r, c = evaluate(ft, nm, Ft, I, t_ls, t_gt, aam, S); rows += r; curves.update(c)
                print(f"{nm} done ({time.time() - t0:.0f}s)", flush=True)
    new = pd.DataFrame(rows); csv = os.path.join(OUT, "feat_eval.csv"); npz = os.path.join(OUT, "feat_eval_curves.npz")
    if a.pattern != "*" and os.path.exists(csv):
        old = pd.read_csv(csv); new = pd.concat([old[~old.method.isin(set(new.method))], new])
        oc = dict(np.load(npz)); oc.update(curves); curves = oc
    new.to_csv(csv, index=False)
    np.savez_compressed(npz, **curves)
    print("wrote feat_eval.csv", len(new))


if __name__ == "__main__":
    main()
