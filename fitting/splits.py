"""Five grouped cross-validation splits over the 827 MTSD-train signs.

Split k (seed k): held-out = fold k; inner val = 10% of the remaining images (seed k), used for model
selection / early stopping; fit = the rest; test = the fixed MTSD-val set (116 signs).
Folds are grouped by image (all signs of an image share a fold) and balanced by sign count.

Select a split with the environment variable LVPCA_SPLIT=k (inherited by subprocesses). When it is unset,
all loaders use the legacy single split (outputs/context_{fit,val,test}.npz, outputs/*.pt, *_runs/).

Files: outputs/splits/pool_train.npz  (all train context crops in sign40_train_boxes.csv row order)
       outputs/splits/folds.csv       (row, img, fold)
       outputs/splits/k{k}/           (per-split models, targets, runs, logs)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import config as C
OUT = C.OUT_DIR                     # outputs/ (sign40) or outputs/<dataset>/ (LVPCA_DATASET)
ROOT = os.path.join(OUT, "splits")
NFOLD, FOLD_SEED, VAL_FRAC = 5, 2026, 0.10


def current():
    v = os.environ.get("LVPCA_SPLIT", "")
    return int(v) if v != "" else None


def split_dir(k=None, make=True):
    k = current() if k is None else k
    if k is None:
        return OUT
    d = os.path.join(ROOT, f"k{k}")
    if make:
        os.makedirs(d, exist_ok=True)
    return d


def path(name, k=None):
    """Per-split location of an output file (legacy outputs/<name> when no split is active)."""
    return os.path.join(split_dir(k), name)


def runs_dir(kind, k=None):
    """kind: 'aam_runs' | 'feat_runs' (+ LVPCA_RUN_SUFFIX, e.g. '_smoke' for scratch runs)."""
    d = os.path.join(split_dir(k), kind + os.environ.get("LVPCA_RUN_SUFFIX", "")); os.makedirs(d, exist_ok=True); return d


def build_pool():
    tb = pd.read_csv(os.path.join(OUT, C.TRAIN_BOXES))
    f, v = (np.load(os.path.join(OUT, f"context_{s}.npz"), allow_pickle=True) for s in ("fit", "val"))
    is_val = tb.img.isin(set(v["img"])).values
    n = len(tb); rows = {False: np.nonzero(~is_val)[0], True: np.nonzero(is_val)[0]}
    assert len(rows[False]) == len(f["img"]) and len(rows[True]) == len(v["img"])
    out = {}
    for key in ("images", "box", "scale", "img"):
        a = np.empty((n,) + f[key].shape[1:], dtype=f[key].dtype)
        a[rows[False]] = f[key]; a[rows[True]] = v[key]; out[key] = a
    assert (out["img"] == tb.img.values).all()
    os.makedirs(ROOT, exist_ok=True)
    np.savez(os.path.join(ROOT, "pool_train.npz"), **out)
    return out


def make_folds():
    tb = pd.read_csv(os.path.join(OUT, C.TRAIN_BOXES))
    if "limit" in tb.columns:
        return make_folds_stratified(tb)
    cnt = tb.groupby("img").size()
    rng = np.random.default_rng(FOLD_SEED)
    ims = np.array(cnt.index.tolist(), dtype=object); rng.shuffle(ims)
    ims = sorted(ims, key=lambda i: -cnt[i])                 # stable sort: big images first, random order within ties
    load = np.zeros(NFOLD, int); fold_of = {}
    for im in ims:
        k = int(np.argmin(load)); fold_of[im] = k; load[k] += cnt[im]
    df = pd.DataFrame(dict(row=np.arange(len(tb)), img=tb.img.values, fold=tb.img.map(fold_of).values))
    os.makedirs(ROOT, exist_ok=True); df.to_csv(os.path.join(ROOT, "folds.csv"), index=False)
    return df


def make_folds_stratified(tb):
    """Class-stratified grouped folds: images (all their signs together) are assigned greedily, largest first,
    to the fold whose per-class loads (relative to each class's target count per fold) stay lowest."""
    cls = tb["limit"].astype(str).values; classes = sorted(set(cls), key=lambda c: (len(c), c))
    ci = {c: i for i, c in enumerate(classes)}
    per_img = {}
    for im, c in zip(tb.img.values, cls):
        v = per_img.setdefault(im, np.zeros(len(classes))); v[ci[c]] += 1
    target = np.array([np.sum(cls == c) for c in classes], float) / NFOLD
    rng = np.random.default_rng(FOLD_SEED)
    ims = np.array(list(per_img), dtype=object); rng.shuffle(ims)
    ims = sorted(ims, key=lambda i: -per_img[i].sum())
    load = np.zeros((NFOLD, len(classes))); fold_of = {}
    for im in ims:
        v = per_img[im]
        cost = [((load[k] + v) / target)[v > 0].max() + 1e-3 * load[k].sum() for k in range(NFOLD)]
        k = int(np.argmin(cost)); fold_of[im] = k; load[k] += v
    df = pd.DataFrame(dict(row=np.arange(len(tb)), img=tb.img.values, cls=cls, fold=tb.img.map(fold_of).values))
    os.makedirs(ROOT, exist_ok=True); df.to_csv(os.path.join(ROOT, "folds.csv"), index=False)
    return df


def indices(k):
    """Row indices into the train pool: dict fit / val / heldout."""
    df = pd.read_csv(os.path.join(ROOT, "folds.csv"))
    held = df.row.values[df.fold.values == k]
    tr = df[df.fold != k]
    ims = np.array(sorted(tr.img.unique().tolist()), dtype=object); np.random.default_rng(k).shuffle(ims)
    vim = set(ims[: int(round(VAL_FRAC * len(ims)))])
    isv = tr.img.isin(vim).values
    return dict(fit=tr.row.values[~isv], val=tr.row.values[isv], heldout=held)


_POOL = None


def load_context(name, k=None):
    """Context crops of split part `name` (fit | val | heldout | test) as a dict like context_<name>.npz."""
    global _POOL
    k = current() if k is None else k
    if k is None or name == "test":
        assert name != "heldout", "no held-out fold without an active split"
        d = np.load(os.path.join(OUT, f"context_{name}.npz"), allow_pickle=True)
        return {key: d[key] for key in d.files}
    if _POOL is None:
        d = np.load(os.path.join(ROOT, "pool_train.npz"), allow_pickle=True); _POOL = {key: d[key] for key in d.files}
    idx = indices(k)[name]
    return {key: v[idx] for key, v in _POOL.items()} | {"row": idx}


def summary():
    df = pd.read_csv(os.path.join(ROOT, "folds.csv")); test = np.load(os.path.join(OUT, "context_test.npz"), allow_pickle=True)
    rows = []
    for k in range(NFOLD):
        ix = indices(k)
        r = dict(split=k, seed=k)
        for part, v in ix.items():
            r[f"{part}_signs"] = len(v); r[f"{part}_images"] = df.img.values[v].size and len(set(df.img.values[v]))
        r["test_signs"] = len(test["img"]); r["test_images"] = len(set(test["img"]))
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if C.DATASET == "sign40":
        build_pool()                    # other datasets write pool_train.npz directly (e.g. speed_dataset.py)
    make_folds(); s = summary(); s.to_csv(os.path.join(ROOT, "splits_summary.csv"), index=False); print(s)
