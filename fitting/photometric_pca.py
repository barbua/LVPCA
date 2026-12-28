"""Masked PCA appearance model with photometric latent variables.

Model (per color channel ch, for pixels p inside an elliptical mask):

    x[ch, p] ~= a[ch] * ( mu[ch, p] + sum_j U[ch, p, j] c[j] ) + b[ch]

  a (3)  per-channel gain    (exposure / contrast / white balance)
  b (3)  per-channel offset  (brightness / color cast)
  c (k)  appearance coefficients
Total latents: k + 6.

Basis: each training patch is normalized inside the mask (per-channel mean removed,
divided by its pooled std), then PCA via SVD. Latents for any patch are the exact
least-squares solution, found with batched Levenberg-Marquardt (bilinear model).
Optional: --als refines (mu, U) jointly with the latents by alternating least squares
(the prototype showed <=1% train and no val gain, so it is off by default).

Outputs (OUT_DIR):
  sign40_photometric_pca_model.npz  mask (H,W) bool, mean (3,P), components (K,3,P),
                                    eigenvalues (K), patch_shape, pixel_scale
  photometric_eval.csv              masked RMSE vs k for plain / masked / photometric PCA
  photometric_latents_train_k20.npz fitted a, b, c for the training patches at k=20
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import config as C

EVAL_K = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]
LM_ITERS = 30


# ---------------------------------------------------------------- data helpers
def ellipse_mask(h, w):
    """Ellipse inscribed in the h x w patch (pixel centers)."""
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2 <= 1


def triangle_down_mask(h, w):
    """Inverted triangle with vertices at the top-left and top-right box corners and the bottom center
    (pixel centers inside)."""
    yy, xx = np.mgrid[0:h, 0:w]
    xc, yc = xx + 0.5, yy + 0.5
    return np.abs(xc - w / 2) <= (w / 2) * (1 - yc / h)


def sign_mask(h, w, shape=None):
    """Appearance mask for the configured sign shape (config.SHAPE): 'ellipse' or 'triangle_down'."""
    shape = shape or C.SHAPE
    return ellipse_mask(h, w) if shape == "ellipse" else triangle_down_mask(h, w)


def to_masked(X, mask):
    """(n,H,W,3) in [0,1] -> (n,3,P) channel-major masked pixels."""
    return X[:, mask, :].transpose(0, 2, 1)


def to_image(v, mask, fill=0.5):
    """(3,P) -> (H,W,3) with `fill` outside the mask."""
    im = np.full(mask.shape + (3,), fill, dtype=float)
    im[mask] = v.T
    return im


def normalize(Y):
    """Per-channel masked mean offset, pooled std gain."""
    b = Y.mean(2, keepdims=True)
    s = (Y - b).std((1, 2), keepdims=True)
    return (Y - b) / s


# ---------------------------------------------------------------- model
def fit_basis(Ytr):
    n, _, P = Ytr.shape
    Z = normalize(Ytr).reshape(n, -1)
    mu = Z.mean(0)
    _, S, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    ev = S ** 2 / (n - 1)
    return mu.reshape(3, P), Vt.reshape(-1, 3, P).transpose(1, 2, 0), ev   # U: (3,P,K)


def template(mu, U, c):
    return mu[None] + (np.einsum("cpk,nk->ncp", U, c) if U.shape[2] else 0)


def _alternating(Y, mu, U, iters):
    """A few alternating LS sweeps (closed-form a,b | c and c | a,b) as LM init."""
    n, k = len(Y), U.shape[2]
    b = Y.mean(2)
    a = np.ones((n, 3)) * ((Y - b[:, :, None]).std((1, 2)) / (mu - mu.mean(1, keepdims=True)).std())[:, None]
    c = np.zeros((n, k))
    G = np.einsum("cpk,cpl->ckl", U, U); Ux = np.einsum("cpk,ncp->nck", U, Y)
    U1 = U.sum(1); Umu = np.einsum("cpk,cp->ck", U, mu)
    for _ in range(iters):
        if k:
            H = np.einsum("nc,ckl->nkl", a ** 2, G) + 1e-9 * np.eye(k)
            r = np.einsum("nc,nck->nk", a, Ux - b[:, :, None] * U1[None] - a[:, :, None] * Umu[None])
            c = np.linalg.solve(H, r[..., None])[..., 0]
        T = template(mu, U, c)
        Tm, Ym = T.mean(2, keepdims=True), Y.mean(2, keepdims=True)
        a = ((T - Tm) * (Y - Ym)).sum(2) / ((T - Tm) ** 2).sum(2)
        b = (Ym - a[:, :, None] * Tm)[:, :, 0]
    return a, b, c


def fit_latents(Y, mu, U, iters=LM_ITERS, init_alt=3):
    """Exact LS latents (a, b, c) for every patch in Y (n,3,P) by batched,
    per-patch adaptive Levenberg-Marquardt. Returns a (n,3), b (n,3), c (n,k)."""
    n, _, P = Y.shape
    k = U.shape[2]; d = 6 + k
    a, b, c = _alternating(Y, mu, U, init_alt)
    G = np.einsum("cpk,cpl->ckl", U, U); U1 = U.sum(1)

    def resid(a, b, c):
        T = template(mu, U, c)
        return T, Y - a[:, :, None] * T - b[:, :, None]

    T, r = resid(a, b, c)
    f = (r ** 2).sum((1, 2)); lam = np.full(n, 1e-3)
    for _ in range(iters):
        JJ = np.zeros((n, d, d)); Jr = np.zeros((n, d))
        for ch in range(3):
            Tc, rc = T[:, ch], r[:, ch]
            JJ[:, ch, ch] = (Tc ** 2).sum(1)
            JJ[:, ch, 3 + ch] = JJ[:, 3 + ch, ch] = Tc.sum(1)
            JJ[:, 3 + ch, 3 + ch] = P
            Jr[:, ch] = (Tc * rc).sum(1); Jr[:, 3 + ch] = rc.sum(1)
            if k:
                JJ[:, ch, 6:] = a[:, ch:ch + 1] * np.einsum("pk,np->nk", U[ch], Tc)
                JJ[:, 3 + ch, 6:] = a[:, ch:ch + 1] * U1[ch]
                JJ[:, 6:, 6:] += (a[:, ch] ** 2)[:, None, None] * G[ch]
                Jr[:, 6:] += a[:, ch:ch + 1] * np.einsum("pk,np->nk", U[ch], rc)
        if k:
            JJ[:, 6:, :6] = JJ[:, :6, 6:].transpose(0, 2, 1)
        dg = np.einsum("nii->ni", JJ)
        step = np.linalg.solve(JJ + lam[:, None, None] * np.eye(d) * dg[:, None, :], Jr[..., None])[..., 0]
        a2, b2, c2 = a + step[:, :3], b + step[:, 3:6], c + step[:, 6:]
        _, r2 = resid(a2, b2, c2)
        f2 = (r2 ** 2).sum((1, 2)); ok = f2 < f
        a[ok], b[ok], c[ok] = a2[ok], b2[ok], c2[ok]
        f = np.where(ok, f2, f)
        lam = np.where(ok, np.maximum(lam / 3, 1e-9), lam * 10)
        T, r = resid(a, b, c)
    return a, b, c


def reconstruct(Y, mu, U, **kw):
    a, b, c = fit_latents(Y, mu, U, **kw)
    return a[:, :, None] * template(mu, U, c) + b[:, :, None], (a, b, c)


def als_refine(Y, mu, U, iters=30):
    """Jointly refine (mu, U) and latents for a fixed k by alternating LS
    (latents | basis via LM, basis | latents per channel), with gauge fixing."""
    mu, U = mu.copy(), U.copy(); k = U.shape[2]; P = mu.shape[1]
    for _ in range(iters):
        a, b, c = fit_latents(Y, mu, U, iters=10)
        for ch in range(3):
            D = np.c_[a[:, ch], a[:, ch:ch + 1] * c] if k else a[:, ch:ch + 1]
            sol = np.linalg.lstsq(D, Y[:, ch, :] - b[:, ch:ch + 1], rcond=None)[0]
            mu[ch] = sol[0]
            if k:
                U[ch] = sol[1:].T
        # gauge: zero-mean coefficients, unit mean gain, orthonormal principal-axis basis
        if k:
            mu = mu + np.einsum("cpk,k->cp", U, c.mean(0)); c = c - c.mean(0)
        g = a.mean(0); mu = mu * g[:, None]; U = U * g[:, None, None]
        if k:
            Q, R = np.linalg.qr(U.reshape(-1, k)); c = c @ R.T
            _, V = np.linalg.eigh(np.atleast_2d(np.cov(c.T))); V = V[:, ::-1]
            U = (Q @ V).reshape(3, P, k)
    return mu, U


def load_model(path=None):
    m = np.load(path or os.path.join(C.OUT_DIR, "sign40_photometric_pca_model.npz"))
    return m["mask"], m["mean"].astype(np.float64), m["components"].astype(np.float64).transpose(1, 2, 0), m["eigenvalues"]


def fit_patch(patch_rgb, k, model=None):
    """Convenience: fit one (H,W,3) uint8 or [0,1] patch. Returns dict of latents + reconstruction image."""
    mask, mu, U, _ = model or load_model()
    x = np.asarray(patch_rgb, dtype=np.float64)
    if x.max() > 1.5:
        x = x / 255.0
    Y = to_masked(x[None], mask)
    R, (a, b, c) = reconstruct(Y, mu, U[:, :, :k])
    return dict(gain=a[0], offset=b[0], coeffs=c[0], recon=to_image(R[0], mask), rmse=float(np.sqrt(((Y - R) ** 2).mean())))


# ---------------------------------------------------------------- pipeline
def rms(A, B):
    return float(np.sqrt(((A - B) ** 2).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--als", action="store_true", help="also evaluate ALS-refined bases (slow)")
    args = ap.parse_args(argv)
    t0 = time.time()
    Xtr = np.load(os.path.join(C.OUT_DIR, "crops.npy")).astype(np.float64) / 255
    Xva = np.load(os.path.join(C.OUT_DIR, "crops_val.npy")).astype(np.float64) / 255
    n, H, W, _ = Xtr.shape
    mask = ellipse_mask(H, W)
    Ytr, Yva = to_masked(Xtr, mask), to_masked(Xva, mask)
    mu, U, ev = fit_basis(Ytr)
    np.savez_compressed(os.path.join(C.OUT_DIR, "sign40_photometric_pca_model.npz"),
                        mask=mask, mean=mu.astype(np.float32), components=U.transpose(2, 0, 1).astype(np.float32),
                        eigenvalues=ev.astype(np.float32), patch_shape=np.array([H, W, 3]),
                        pixel_scale=np.float32(1 / 255), label=C.LABEL, n_train=n)

    # baselines: plain (unmasked) PCA from fit_pca.py, and PCA on masked pixels only
    pm = np.load(os.path.join(C.OUT_DIR, "sign40_pca_model.npz"))
    pmu, pV = pm["mean"].astype(np.float64), pm["components"].astype(np.float64)
    Ftr, Fva = Ytr.reshape(n, -1), Yva.reshape(len(Yva), -1)
    mmu = Ftr.mean(0); _, _, mV = np.linalg.svd(Ftr - mmu, full_matrices=False)

    def plain_masked_rmse(X, Y, k):
        A = X.reshape(len(X), -1)
        R = ((A - pmu) @ pV[:k].T) @ pV[:k] + pmu if k else np.broadcast_to(pmu, A.shape)
        return rms(Y, to_masked(R.reshape(X.shape), mask))

    def masked_rmse(F, k):
        R = ((F - mmu) @ mV[:k].T) @ mV[:k] + mmu if k else np.broadcast_to(mmu, F.shape)
        return rms(F, R)

    rows = []
    for k in EVAL_K:
        Rtr, lat = reconstruct(Ytr, mu, U[:, :, :k]); Rva, _ = reconstruct(Yva, mu, U[:, :, :k])
        row = dict(k=k, plain_train=plain_masked_rmse(Xtr, Ytr, k), plain_val=plain_masked_rmse(Xva, Yva, k),
                   masked_train=masked_rmse(Ftr, k), masked_val=masked_rmse(Fva, k),
                   photo_train=rms(Ytr, Rtr), photo_val=rms(Yva, Rva))
        if args.als and k <= 50:
            amu, aU = als_refine(Ytr, mu, U[:, :, :k])
            row["als_train"] = rms(Ytr, reconstruct(Ytr, amu, aU)[0]); row["als_val"] = rms(Yva, reconstruct(Yva, amu, aU)[0])
        rows.append(row)
        if k == 20:
            np.savez(os.path.join(C.OUT_DIR, "photometric_latents_train_k20.npz"), gain=lat[0], offset=lat[1], coeffs=lat[2])
        print(f"k={k:3d}  " + "  ".join(f"{kk}={v * 255:.2f}" for kk, v in row.items() if kk != "k"), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.OUT_DIR, "photometric_eval.csv"), index=False)
    cev = np.cumsum(ev) / ev.sum()
    json.dump(dict(mask_pixels=int(mask.sum()), patch_pixels=int(H * W),
                   k_for_variance_normalized={f"{int(t * 100)}%": int(np.searchsorted(cev, t) + 1) for t in (0.8, 0.9, 0.95, 0.99)},
                   lm_iters=LM_ITERS),
              open(os.path.join(C.OUT_DIR, "photometric_summary.json"), "w"), indent=2)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
