"""Per-method result files: outputs/results/{method}.csv, rows appended across splits, seeds and reruns.

load() keeps the latest row per (method, split, seed, eval_set, cond, step), so a rerun supersedes rather than
duplicates. Per-start IoU curves go to outputs/results/per_start/{method}_k{split}_s{seed}_{eval_set}.npz.
Set LVPCA_RESULTS to write to another directory (used by the smoke test)."""
import csv, glob, os, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["method", "split", "seed", "eval_set", "cond", "step", "n", "succ", "iou", "iou_ann", "succ_ann", "center_err",
           "scale_err", "rmse", "dnorm", "dnorm_median", "dnorm_pose", "drift_10_100", "rho_median", "frac_rho_lt1",
           "train_sec", "eval_sec", "ckpt", "timestamp"]
KEY = ["method", "split", "seed", "eval_set", "cond", "step"]


def root():
    import config as C
    d = os.environ.get("LVPCA_RESULTS") or os.path.join(C.OUT_DIR, "results")
    os.makedirs(os.path.join(d, "per_start"), exist_ok=True); return d


def append_rows(method, rows):
    f = os.path.join(root(), f"{method}.csv"); new = not os.path.exists(f)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({**r, "method": method, "timestamp": r.get("timestamp", ts)})


def save_curves(method, split, seed, eval_set, curves):
    np.savez_compressed(os.path.join(root(), "per_start", f"{method}_k{split}_s{seed}_{eval_set}.npz"), **curves)


def load(methods=None, latest=True):
    files = sorted(glob.glob(os.path.join(root(), "*.csv")))
    if methods is not None:
        files = [f for f in files if os.path.basename(f)[:-4] in set(methods)]
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates(KEY, keep="last").reset_index(drop=True) if latest else df


def done(method, split, seed, eval_sets=("heldout", "test")):
    f = os.path.join(root(), f"{method}.csv")
    if not os.path.exists(f):
        return False
    d = pd.read_csv(f, usecols=["split", "seed", "eval_set"])
    d = d[(d.split == split) & (d.seed == seed)]
    return set(eval_sets) <= set(d.eval_set)
