"""Train (if needed) and evaluate one CV job: python cv_job.py SPLIT JOB [--seed S] [--smoke]

Training uses the active split's fit/val parts; evaluation runs on its held-out fold and on the fixed test set
(training-distribution and wide starts, translation and scale sweeps; steps 10 and 100), with the same seeded
starts as eval_aam.make_starts. Rows go to outputs/results/{method}.csv (one file per method).
--smoke: 30 training steps, scratch run folders (*_smoke) and results dir, evaluation on 10 signs per set."""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("split", type=int); ap.add_argument("job"); ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
SEED = A.split if A.seed is None else A.seed
os.environ["LVPCA_SPLIT"] = str(A.split)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if A.smoke:
    os.environ["LVPCA_RUN_SUFFIX"] = "_smoke"
    import config as C
    os.environ.setdefault("LVPCA_RESULTS", os.path.join(C.OUT_DIR, "results_smoke"))
import torch
import splits, results
from methods import JOBS

J = JOBS[A.job]
os.environ["LVPCA_FEAT"] = J.get("feat", "dinov3")      # feature backbone of this job (set before feat_aam is imported)
EVAL_SETS = ["heldout", "test"]


def with_steps(args, n):
    out, skip = [], False
    for x in args:
        if skip:
            skip = False; continue
        if x == "--steps":
            skip = True; continue
        out.append(x)
    return out + ["--steps", str(n)]


def train():
    """Returns (checkpoint path, training seconds)."""
    if J["kind"] == "ls":
        return None, 0.0
    import train_aam, feat_aam
    rd = train_aam.RUNS if J["kind"] == "pixel" else feat_aam.RUNS
    ck = os.path.join(rd, J["ckpt"].format(s=SEED) + ".pt"); side = ck[:-3] + ".time.json"
    if os.path.exists(ck):
        return ck, json.load(open(side))["train_sec"] if os.path.exists(side) else float("nan")
    args = J["args"] + ["--seed", str(SEED)]
    if A.smoke and "classic" not in args:
        args = with_steps(args, 30)
    t0 = time.time()
    (train_aam.main if J["kind"] == "pixel" else feat_aam.main_train)(args)
    sec = time.time() - t0
    assert os.path.exists(ck), f"expected checkpoint {ck}"
    json.dump(dict(train_sec=sec, args=args), open(side, "w"))
    return ck, sec


def class_rows(cur, cls, n):
    """Per-class and class-balanced (macro) success/IoU at steps 10 and 100 from per-start IoU curves.
    For dist_train / dist_wide, start i belongs to sign i % n (eval_aam.make_starts)."""
    import numpy as np
    from eval_aam import REC
    rows = []
    for cond in ("dist_train", "dist_wide"):
        key = f"{cond}|iou"
        if key not in cur:
            continue
        iou = np.asarray(cur[key]); c = np.asarray(cls)[np.arange(iou.shape[1]) % n]
        for step in (10, 100):
            v = iou[REC.index(step)]; per = []
            for lab in sorted(set(c), key=lambda x: (len(x), x)):
                m = c == lab; s_ = float((v[m] >= 0.8).mean()); per.append(s_)
                rows.append(dict(cond=f"{cond}|cls={lab}", step=step, n=int(m.sum()), succ=s_, iou=float(v[m].mean())))
            rows.append(dict(cond=f"{cond}|macro", step=step, n=len(per), succ=float(np.mean(per)),
                             iou=float(np.mean([r["iou"] for r in rows[-len(per):]]))))
    return rows


def evaluate(ck, train_sec):
    import eval_aam
    from aam_model import AAM, load_split
    aam = AAM(k=20); T = torch.load(splits.path("aam_targets.pt"))
    cpt = torch.load(ck) if ck else None
    feat = None
    if J["kind"] == "feat":
        import feat_aam
        feat = feat_aam.load_appearance_models(poses=cpt.get("app_poses", "ls") if cpt else "ls", margin=cpt.get("app_margin", 0.0) if cpt else 0.0,
                                                 bg=cpt.get("app_bg", "none") if cpt else "none")
    for es in EVAL_SETS:
        t0 = time.time()
        I, _ = load_split(es); h_ls, h_gt = T[es]["ls"].cuda(), T[es]["gt"].cuda()
        cls = splits.load_context(es).get("cls")          # class labels (speed-limit dataset), else None
        nsel = 10 if A.smoke else len(I)
        I, h_ls, h_gt = I[:nsel], h_ls[:nsel], h_gt[:nsel]
        S = eval_aam.make_starts(aam, I, h_ls)
        out = {}
        if J["kind"] == "ls":
            rows = eval_aam.evaluate_ls(aam, I, h_ls, h_gt, S)
            out["pix_direct_ls"] = (rows, {})
        elif J["kind"] == "pixel":
            from train_aam import make_reg
            reg = make_reg(cpt["reg"], aam, cpt.get("project", False)); reg.load_state_dict(cpt["state_dict"]); reg.eval()
            for m, v in J["methods"].items():
                rows, cur = eval_aam.evaluate_method(aam, m, reg, I, h_ls, h_gt, S, search=(v == "search"))
                out[m] = (rows, {f"{c}|{k}": a for c, d in cur.items() for k, a in d.items()})
        else:
            import feat_eval
            from feat_aam import make_fitter, ClassicSearch
            D, space, pca, ae = feat
            fit = make_fitter(cpt["app"], space, pca, ae, cpt.get("reg", "cnn")); fit.reg.load_state_dict(cpt["state_dict"]); fit.eval()
            Ft = D[es][0][:nsel]
            S_gt = None
            for m, v in J["methods"].items():
                ft = ClassicSearch(fit) if v == "search" else fit
                if v == "dyn_gt":          # starts around, and success against, the annotation box
                    S_gt = S_gt or eval_aam.make_starts(aam, I, h_gt)
                    rows, cur = feat_eval.evaluate(ft, m, Ft, I, h_gt[:, :4], h_gt[:, :4], aam, S_gt)
                else:
                    rows, cur = feat_eval.evaluate(ft, m, Ft, I, h_ls[:, :4], h_gt[:, :4], aam, S)
                out[m] = (rows, {k.split("|", 1)[1]: a for k, a in cur.items()})
        sec = time.time() - t0
        for m, (rows, cur) in out.items():
            for r in rows:
                r.update(split=A.split, seed=SEED, eval_set=es, train_sec=train_sec, eval_sec=sec,
                         ckpt=os.path.relpath(ck, HERE) if ck else "")
            if cls is not None and cur:
                extra = class_rows(cur, cls[:nsel], nsel)
                for r in extra:
                    r.update(method=m, split=A.split, seed=SEED, eval_set=es, train_sec=train_sec, eval_sec=sec,
                             ckpt=os.path.relpath(ck, HERE) if ck else "")
                rows = rows + extra
            results.append_rows(m, rows); results.save_curves(m, A.split, SEED, es, cur)
        print(f"[k{A.split} {A.job}] {es}: {len(I)} signs, {sec:.0f}s", flush=True)


if __name__ == "__main__":
    if all(results.done(m, A.split, SEED) for m in J["methods"]):
        print(f"[k{A.split} {A.job}] already done"); sys.exit(0)
    for d in J["deps"]:
        dj = JOBS[d]; rd = os.path.join(splits.split_dir(), ("aam_runs" if dj["kind"] == "pixel" else "feat_runs" + ("" if dj.get("feat", "dinov3") == "dinov3" else "_" + dj["feat"])) + os.environ.get("LVPCA_RUN_SUFFIX", ""))
        assert os.path.exists(os.path.join(rd, dj["ckpt"].format(s=SEED) + ".pt")), f"missing dependency {d}"
    t0 = time.time(); ck, ts = train(); print(f"[k{A.split} {A.job}] trained in {ts:.0f}s", flush=True)
    evaluate(ck, ts); print(f"[k{A.split} {A.job}] done in {time.time() - t0:.0f}s", flush=True)
