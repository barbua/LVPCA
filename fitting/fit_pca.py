"""Fit PCA (via SVD) to the RGB training patches and evaluate least-squares
reconstruction on train and held-out val patches.

Model: x ~= mean + sum_k c_k u_k,  c_k = u_k^T (x - mean); pixels scaled to [0, 1].
Outputs: sign40_pca_model.npz, pca_eval.csv
"""
import json, os
import numpy as np
import pandas as pd
import config as C

EVAL_K = [1, 2, 5, 10, 20, 50, 100, 200]


def load_patches(name):
    X = np.load(os.path.join(C.OUT_DIR, name))
    return X.reshape(len(X), -1).astype(np.float64) / 255.0


def fit(A):
    mu = A.mean(0)
    _, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
    ev = S ** 2 / (len(A) - 1)
    return mu, Vt, ev


def project(B, mu, Vt, k):
    return (B - mu) @ Vt[:k].T


def reconstruct(B, mu, Vt, k):
    if k == 0:
        return np.broadcast_to(mu, B.shape)
    return project(B, mu, Vt, k) @ Vt[:k] + mu


def rmse(B, mu, Vt, k):
    return float(np.sqrt(((B - reconstruct(B, mu, Vt, k)) ** 2).mean()))


def load_model(path=None):
    m = np.load(path or os.path.join(C.OUT_DIR, "sign40_pca_model.npz"))
    return m["mean"].astype(np.float64), m["components"].astype(np.float64), m["eigenvalues"], tuple(m["patch_shape"])


def main():
    meta = json.load(open(os.path.join(C.OUT_DIR, "patch_size.json")))
    mh, mw = meta["patch_h"], meta["patch_w"]
    A, Av = load_patches("crops.npy"), load_patches("crops_val.npy")
    mu, Vt, ev = fit(A)
    cev = np.cumsum(ev) / ev.sum()
    np.savez_compressed(os.path.join(C.OUT_DIR, "sign40_pca_model.npz"),
                        mean=mu.astype(np.float32), components=Vt.astype(np.float32),
                        eigenvalues=ev.astype(np.float32), patch_shape=np.array([mh, mw, 3]),
                        pixel_scale=np.float32(1 / 255), label=C.LABEL, n_train=len(A))
    tab = pd.DataFrame(dict(k=EVAL_K, cum_var=[cev[k - 1] for k in EVAL_K],
                            train_rmse=[rmse(A, mu, Vt, k) for k in EVAL_K],
                            val_rmse=[rmse(Av, mu, Vt, k) for k in EVAL_K]))
    tab.to_csv(os.path.join(C.OUT_DIR, "pca_eval.csv"), index=False)
    kq = {f"{int(t * 100)}%": int(np.searchsorted(cev, t) + 1) for t in (0.8, 0.9, 0.95, 0.99)}
    json.dump(dict(k_for_variance=kq, val_rmse_mean_only=rmse(Av, mu, Vt, 0)),
              open(os.path.join(C.OUT_DIR, "pca_summary.json"), "w"), indent=2)
    print(tab.round(4).to_string(index=False))
    print("components for variance thresholds:", kq)


if __name__ == "__main__":
    main()
