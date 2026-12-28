"""Reconstruction analysis (paper Section 5, 'The record describes the sign'; p3_tables/reconstruction_sp0.csv).
Partition 0, test signs with a correct-family fit with IoU >= 0.5 (best per sign), YOLOv8s templates, heads-retrained
proposals. Compares the transmitted per-family pixel PCA (20 coefficients, fp16) with decoders from the template's own
20 feature coefficients (ridge; ridge on photometrically normalized patches plus per-channel mean and contrast; RBF
kernel ridge, cross-validated on training signs). Input: recon_codes_p3.npz (from recon_codes_p3.py)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import numpy as np, pandas as pd
# Load reconstruction codes computed by recon_codes.py
Z = np.load(RP.DETECTOR + '/recon_codes_c3.npz')
Xtr = Z['train_codes']
Ptr = Z['train_patches'].reshape(len(Z['train_codes']), -1) / 255.
Ftr = Z['train_fam']
Xte = Z['test_codes']
Pte = Z['test_patches'].reshape(len(Z['test_codes']), -1) / 255.
Fte = Z['test_fam']
cls_te = Z['test_cls']

def ridge_fit(X, Y, lam):
    Xa = np.c_[X, np.ones(len(X))]
    A = Xa.T @ Xa
    A[:-1, :-1] += lam * np.eye(X.shape[1])
    return np.linalg.solve(A, Xa.T @ Y)

def ridge_pred(B, X):
    return np.c_[X, np.ones(len(X))] @ B

lams = [0.1, 1, 10, 100, 1000]
rng = np.random.default_rng(0)

dec = {}
pca = {}
rec = {
    'code': np.zeros_like(Pte),
    'pix': np.zeros_like(Pte),
    'mean': np.zeros_like(Pte)
}

for f in range(3):
    mtr = Ftr == f
    mte = Fte == f
    X, Y = Xtr[mtr], Ptr[mtr]
    folds = rng.permutation(len(X)) % 5
    cv = {}
    for lam in lams:
        e = 0
        for k_ in range(5):
            B = ridge_fit(X[folds != k_], Y[folds != k_], lam)
            e += ((ridge_pred(B, X[folds == k_]) - Y[folds == k_]) ** 2).sum()
        cv[lam] = e / Y.size
    lam = min(cv, key=cv.get)
    B = ridge_fit(X, Y, lam)
    dec[f] = (B, lam)
    mu = Y.mean(0)
    U, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
    V = Vt[:20]
    pca[f] = (mu, V)
    rec['code'][mte] = ridge_pred(B, Xte[mte]).clip(0, 1)
    rec['pix'][mte] = (mu + (Pte[mte] - mu) @ V.T @ V).clip(0, 1)
    rec['mean'][mte] = mu

def norm_ch(P):
    Q = P.reshape(len(P), 40 * 40, 3)
    m = Q.mean(1, keepdims=True)
    s = Q.std(1, keepdims=True) + 1e-3
    return ((Q - m) / s).reshape(len(P), -1), m, s

Ntr, mtr_, str_ = norm_ch(Ptr)
Nte, mte_, ste_ = norm_ch(Pte)

rec['code_ph'] = np.zeros_like(Pte)
rec['mean_ph'] = np.zeros_like(Pte)

for f in range(3):
    a = Ftr == f
    b = Fte == f
    X, Y = Xtr[a], Ntr[a]
    folds = np.random.default_rng(0).permutation(len(X)) % 5
    cv = {}
    for lam in lams:
        e = 0
        for k_ in range(5):
            B = ridge_fit(X[folds != k_], Y[folds != k_], lam)
            e += ((ridge_pred(B, X[folds == k_]) - Y[folds == k_]) ** 2).sum()
        cv[lam] = e
    lam = min(cv, key=cv.get)
    B = ridge_fit(X, Y, lam)
    Nh = ridge_pred(B, Xte[b]).reshape(-1, 1600, 3)
    rec['code_ph'][b] = (Nh * ste_[b] + mte_[b]).reshape(b.sum(), -1).clip(0, 1)
    Nm = np.broadcast_to(Y.mean(0).reshape(1, 1600, 3), (b.sum(), 1600, 3))
    rec['mean_ph'][b] = (Nm * ste_[b] + mte_[b]).reshape(b.sum(), -1).clip(0, 1)

# pixel PCA fp16 reconstruction (transmitted)
recon = np.zeros_like(Pte)
for f in range(3):
    b = Fte == f
    mu, V = pca[f]
    c = ((Pte[b] - mu) @ V.T).astype(np.float16)
    recon[b] = (mu + c.astype(np.float64) @ V).clip(0, 1)

def stats_(Yh):
    rmse = np.sqrt(((Yh - Pte) ** 2).mean(1))
    r2 = 1 - ((Yh - Pte) ** 2).sum() / ((Pte - rec['mean']) ** 2).sum()
    return rmse.mean(), r2

r2_all = 1 - ((recon - Pte) ** 2).sum() / ((Pte - rec['mean']) ** 2).sum()
rmse_all = np.sqrt(((recon - Pte) ** 2).mean(1)).mean()


# RBF kernel-ridge decoder from the template's feature codes to the pixels, 5-fold CV on the training signs of each
# family (held-out training signs); best (gamma, lambda) per family by CV error; R2 pooled over families vs. family mean
def kr_cv(X, Y, gam, lam, folds):
    out = np.zeros_like(Y)
    for k_ in range(5):
        tr, te = folds != k_, folds == k_
        Xs = X[tr]; mu_x, sd_x = Xs.mean(0), Xs.std(0) + 1e-6
        A = (Xs - mu_x) / sd_x; Bq = (X[te] - mu_x) / sd_x
        d2 = lambda P, Q: (P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None] - 2 * P @ Q.T
        K = np.exp(-gam * d2(A, A) / A.shape[1]); Kq = np.exp(-gam * d2(Bq, A) / A.shape[1])
        ym = Y[tr].mean(0)
        alpha = np.linalg.solve(K + lam * np.eye(len(K)), Y[tr] - ym)
        out[te] = Kq @ alpha + ym
    return out
num = 0.; den = 0.
for f in range(3):
    a = Ftr == f; X, Y = Xtr[a], Ptr[a]
    folds = np.random.default_rng(0).permutation(len(X)) % 5
    best = None
    for gam in [0.1, 0.3, 1, 3, 10]:
        for lam in [0.01, 0.1, 1, 10]:
            Yh = kr_cv(X, Y, gam, lam, folds).clip(0, 1); e = ((Yh - Y) ** 2).sum()
            if best is None or e < best[0]: best = (e, gam, lam)
    # CV residual vs. the out-of-fold family mean
    m0 = np.zeros_like(Y)
    for k_ in range(5): m0[folds == k_] = Y[folds != k_].mean(0)
    num += best[0]; den += ((Y - m0) ** 2).sum()
    print('kernel decoder family', f, 'gamma', best[1], 'lambda', best[2])
r2_kernel_cv = 1 - num / den

rows = [dict(reconstruction=k, R2_vs_family_mean=stats_(rec[k])[1], rmse=stats_(rec[k])[0]) for k in ['mean', 'code', 'mean_ph', 'code_ph', 'pix']]
rows.append(dict(reconstruction='pixel PCA fp16 (transmitted)', R2_vs_family_mean=r2_all, rmse=rmse_all))
for f in range(3):
    b = Fte == f
    rows.append(dict(reconstruction=f'pixel PCA fp16, family {f} (n={int(b.sum())})',
                     R2_vs_family_mean=1 - ((recon[b] - Pte[b]) ** 2).sum() / ((Pte[b] - rec['mean'][b]) ** 2).sum(),
                     rmse=np.sqrt(((recon[b] - Pte[b]) ** 2).mean(1)).mean()))
rows.append(dict(reconstruction='feature code, RBF kernel ridge, 5-fold CV on training signs', R2_vs_family_mean=r2_kernel_cv, rmse=np.nan))
D = pd.DataFrame(rows); D.to_csv('p3_tables/reconstruction_sp0.csv', index=False)
print('n test', len(Pte), 'n train', len(Ptr)); print(D.round(4).to_string())
