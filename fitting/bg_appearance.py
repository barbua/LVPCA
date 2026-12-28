"""Hybrid appearance for the yield sign: least squares inside the sign, a descriptive background model in the band.

The fitter samples DINOv3 features over the enlarged margin-band frame (feat_aam.FeatSpace(margin=delta)). Positions
inside the inverted triangle are normalized per patch and explained by the feature PCA by least squares, as before.
Positions in the band between the triangle and the triangle enlarged by 1 + delta are explained by a background model
fitted to the bands around the training signs at their annotation boxes:
  "gauss": position-independent Gaussian background (channel mean mu, full covariance S): r_b = W (f - mu).
  "homog": homogeneous background, described by its own mean over the band (the least-squares constant, fitted per
           patch) with a pooled within-band covariance S_w: r_b = W_w (f - mean_band(f)).
W = (S + eps tr(S)/C I)^(-1/2). The CNN regressor sees the combined residual image (same layout as the margin model)."""
import torch
import torch.nn as nn


def inside_mask(space):
    """Sign (triangle at scale 1) positions among the margin-frame positions (space.u, space.v in box units)."""
    u, v = space.u, space.v
    return (u.abs() <= 0.5 * (0.5 - v)) & (v >= -0.5)


def whitener(S, eps):
    C = S.shape[0]; S = S + eps * torch.trace(S) / C * torch.eye(C, device=S.device, dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    return (V * e.clamp_min(1e-12).rsqrt()) @ V.T


class HybridAppearance(nn.Module):
    def __init__(self, space, F_fit, h_fit, kind, k=20, eps=0.05, chunk=256):
        super().__init__()
        from feat_aam import PCAAppearance
        assert kind in ("gauss", "homog") and space.margin > 0
        self.kind = kind
        inn = inside_mask(space); self.register_buffer("inn", inn); self.register_buffer("band", ~inn)
        Nin, X = [], []
        with torch.no_grad():
            for i in range(0, len(F_fit), chunk):
                f = space.sample(F_fit[i:i + chunk], h_fit[i:i + chunk, :4])
                Nin.append(space.normalize(f[:, :, inn]))
                b = f[:, :, ~inn]
                X.append((b - b.mean(2, keepdim=True)) if kind == "homog" else b)
        self.pca = PCAAppearance(torch.cat(Nin), k=k)
        X = torch.cat(X).permute(0, 2, 1).reshape(-1, X[0].shape[1]).double()
        mu = X.mean(0) if kind == "gauss" else torch.zeros(X.shape[1], device=X.device, dtype=X.dtype)
        S = ((X - mu).T @ (X - mu)) / (len(X) - 1)
        self.register_buffer("mu", mu.float()); self.register_buffer("W", whitener(S, eps).float())
        self.ev = self.pca.ev

    def residual_from(self, f):
        """f: raw sampled features (B, C, P) over the margin frame -> residual (B, C, P)."""
        r = torch.empty_like(f)
        n = f[:, :, self.inn].contiguous()
        from feat_aam import FeatSpace
        n = FeatSpace.normalize(n); r[:, :, self.inn] = n - self.pca(n)
        b = f[:, :, self.band]
        b = b - b.mean(2, keepdim=True) if self.kind == "homog" else b - self.mu[None, :, None]
        r[:, :, self.band] = torch.einsum("dc,bcp->bdp", self.W, b)
        return r

    def energies(self, f):
        r = self.residual_from(f)
        return r[:, :, self.inn].pow(2).mean((1, 2)), r[:, :, self.band].pow(2).mean((1, 2))
