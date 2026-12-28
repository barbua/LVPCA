"""Differentiable Active Appearance Model for the speed-limit-40 sign (PyTorch).

State h (B, 30) = [cx, cy, lw, lh | la(3) | b(3) | c(K=20)]
  cx, cy  box center in context-crop pixels; lw, lh = log box width / height
  la      log per-channel gain;  b per-channel offset;  c appearance coefficients
Model image inside the elliptical mask (3, P):   m = a * (mu + U c) + b
Warp: patch pixel with frame coords (u, v) in (-1/2, 1/2) maps to image point
      (cx + w u, cy + h v) and is sampled bilinearly (grid_sample).
Residuals
  r_img  = s - m                       (image space; the least-squares objective)
  r_norm = (s - b) / a - (mu + U c)    (normalized frame, AAM-style regressor input)
Dynamics: h_{t+1} = F(h_t) = h_t (+) R(r_norm(h_t)), where (+) applies a dimensionless
correction d (B, 30) in the patch frame:
  cx += w d0, cy += h d1, lw += d2, lh += d3, la += d[4:7], b += abar d[7:10], c += sigma d[10:]
  (abar = pooled gain, floored at 0.01)
A fixed point h* satisfies R(r(h*)) = 0.
"""
import math, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

import splits                     # split-aware paths (LVPCA_SPLIT) and dataset root (LVPCA_DATASET)
OUT = splits.OUT
NPOSE, NPHOT = 4, 6


class AAM(nn.Module):
    def __init__(self, k=20, model_path=None, device="cuda", dtype=torch.float32):
        super().__init__()
        m = np.load(model_path or splits.path("sign40_photometric_pca_model.npz"))
        mask = m["mask"]; H, W = mask.shape
        self.H, self.W, self.k = H, W, k
        self.register_buffer("mask", torch.tensor(mask))
        self.register_buffer("mu", torch.tensor(m["mean"], dtype=dtype))                         # (3,P)
        self.register_buffer("U", torch.tensor(m["components"][:k], dtype=dtype).permute(1, 2, 0).contiguous())  # (3,P,k)
        self.register_buffer("sigma", torch.tensor(np.sqrt(m["eigenvalues"][:k]), dtype=dtype))  # (k,)
        yy, xx = np.nonzero(mask)
        # uv_scale > 1: the patch grid spans uv_scale box sizes around the box center (margin-band masks);
        # the annotated box is always u, v in [-0.5, 0.5]. Default 1 (patch = box).
        sc = float(m["uv_scale"]) if "uv_scale" in m.files else 1.0; self.uv_scale = sc
        self.register_buffer("u", torch.tensor(((xx + 0.5) / W - 0.5) * sc, dtype=dtype))
        self.register_buffer("v", torch.tensor(((yy + 0.5) / H - 0.5) * sc, dtype=dtype))
        self.P = int(mask.sum()); self.D = NPOSE + NPHOT + k
        self.to(device)

    # ---------------------------------------------------------------- pieces
    @staticmethod
    def split(h):
        return h[:, :4], h[:, 4:7], h[:, 7:10], h[:, 10:]

    def sample(self, I, pose):
        """I (B,3,S,S) in [0,1]; pose (B,4) -> samples (B,3,P)."""
        S = I.shape[-1]
        cx, cy, lw, lh = pose.unbind(1)
        x = cx[:, None] + lw.exp()[:, None] * self.u[None]
        y = cy[:, None] + lh.exp()[:, None] * self.v[None]
        grid = torch.stack([2 * x / S - 1, 2 * y / S - 1], -1)[:, None]          # (B,1,P,2)
        return Fnn.grid_sample(I, grid, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]

    def template(self, c):
        return self.mu[None] + torch.einsum("cpk,bk->bcp", self.U, c)

    def residuals(self, I, h):
        pose, la, b, c = self.split(h)
        s = self.sample(I, pose); T = self.template(c); a = la.exp()[:, :, None]
        r_img = s - a * T - b[:, :, None]
        r_norm = (s - b[:, :, None]) / a - T
        return r_img, r_norm, s

    def reg_input(self, I, h):
        """Regressor input: image-space residual scaled by the sample's pooled std,
        r = (s - a(mu+Uc) - b) / std(s), shape (B,3,P). Contrast invariant and finite."""
        r_img, _, s = self.residuals(I, h)
        sd = ((s - s.mean(2, keepdim=True)).pow(2).mean((1, 2), keepdim=True) + 1e-6).sqrt()
        return r_img / sd

    def correction(self, h, h_tgt):
        """The d with h (+) d = h_tgt (inverse of `apply`, evaluated in the current frame)."""
        w, hh = h[:, 2].exp(), h[:, 3].exp(); a = self.bscale(h)
        return torch.cat([(h_tgt[:, :1] - h[:, :1]) / w[:, None], (h_tgt[:, 1:2] - h[:, 1:2]) / hh[:, None],
                          h_tgt[:, 2:4] - h[:, 2:4], h_tgt[:, 4:7] - h[:, 4:7], (h_tgt[:, 7:10] - h[:, 7:10]) / a,
                          (h_tgt[:, 10:] - h[:, 10:]) / self.sigma[None]], 1)

    def clamp(self, h):
        """Numerical safety box for iterated dynamics (inactive near valid solutions)."""
        S = 160.0
        return torch.cat([h[:, :2].clamp(-S, 2 * S), h[:, 2:4].clamp(math.log(4.0), math.log(400.0)),
                          h[:, 4:7].clamp(-8.0, 2.0), h[:, 7:10].clamp(-2.0, 3.0),
                          (h[:, 10:] / self.sigma).clamp(-6, 6) * self.sigma], 1)

    def to_image(self, x, fill=0.0):
        """(B,3,P) -> (B,3,H,W) with `fill` outside the mask."""
        out = x.new_full((x.shape[0], 3, self.H, self.W), fill)
        out[:, :, self.mask] = x
        return out

    @staticmethod
    def bscale(h):
        """Scale for offset updates/errors: pooled gain over channels, floored at 0.01
        (a single channel's gain can be ~0 for washed-out signs)."""
        return h[:, 4:7].exp().mean(1, keepdim=True).clamp_min(0.01)

    def apply(self, h, d):
        """h (+) d with the patch-frame parameterization (see module docstring)."""
        w, hh = h[:, 2].exp(), h[:, 3].exp(); a = self.bscale(h)
        return torch.cat([h[:, :1] + w[:, None] * d[:, :1], h[:, 1:2] + hh[:, None] * d[:, 1:2],
                          h[:, 2:4] + d[:, 2:4], h[:, 4:7] + d[:, 4:7], h[:, 7:10] + a * d[:, 7:10],
                          h[:, 10:] + self.sigma[None] * d[:, 10:]], 1)

    def error(self, h, h_gt):
        """Dimensionless state error in the ground-truth frame (inverse of `apply`)."""
        w, hh = h_gt[:, 2].exp(), h_gt[:, 3].exp(); a = self.bscale(h_gt)
        return torch.cat([(h[:, :1] - h_gt[:, :1]) / w[:, None], (h[:, 1:2] - h_gt[:, 1:2]) / hh[:, None],
                          h[:, 2:4] - h_gt[:, 2:4], h[:, 4:7] - h_gt[:, 4:7], (h[:, 7:10] - h_gt[:, 7:10]) / a,
                          (h[:, 10:] - h_gt[:, 10:]) / self.sigma[None]], 1)

    # ---------------------------------------------------------------- appearance LS (pose fixed)
    def init_photometric(self, s):
        """Closed-form per-channel LS of the mean template: s ~ a mu + b. Returns la, b."""
        mu = self.mu[None]; mm = mu.mean(2, keepdim=True); sm = s.mean(2, keepdim=True)
        a = ((mu - mm) * (s - sm)).sum(2) / ((mu - mm) ** 2).sum(2)
        a = a.clamp_min(0.01)
        return a.log(), (sm - a[:, :, None] * mm)[:, :, 0]

    def fit_appearance(self, s, iters=30, init_alt=3):
        """Exact LS (a, b, c) for samples s (B,3,P): batched alternating init + adaptive LM.
        Returns la, b, c (gains clamped >= 1e-3 before the log)."""
        B, _, P = s.shape; k = self.k; d = 6 + k; U, mu = self.U, self.mu
        la, b = self.init_photometric(s); a = la.exp(); c = s.new_zeros(B, k)
        G = torch.einsum("cpk,cpl->ckl", U, U); U1 = U.sum(1)
        for _ in range(init_alt):
            H = torch.einsum("bc,ckl->bkl", a ** 2, G) + 1e-9 * torch.eye(k, device=s.device)
            rr = torch.einsum("bc,bck->bk", a, torch.einsum("cpk,bcp->bck", U, s - b[:, :, None] - a[:, :, None] * mu[None]))
            c = torch.linalg.solve(H, rr)
            T = self.template(c); Tm, Sm = T.mean(2, keepdim=True), s.mean(2, keepdim=True)
            a = ((T - Tm) * (s - Sm)).sum(2) / ((T - Tm) ** 2).sum(2); b = (Sm - a[:, :, None] * Tm)[:, :, 0]

        def resid(a, b, c):
            T = self.template(c); return T, s - a[:, :, None] * T - b[:, :, None]

        T, r = resid(a, b, c); f = (r ** 2).sum((1, 2)); lam = torch.full_like(f, 1e-3)
        eye = torch.eye(d, device=s.device)
        for _ in range(iters):
            JJ = s.new_zeros(B, d, d); Jr = s.new_zeros(B, d)
            for ch in range(3):
                Tc, rc = T[:, ch], r[:, ch]
                JJ[:, ch, ch] = (Tc ** 2).sum(1); JJ[:, ch, 3 + ch] = Tc.sum(1); JJ[:, 3 + ch, ch] = Tc.sum(1)
                JJ[:, 3 + ch, 3 + ch] = P
                Jr[:, ch] = (Tc * rc).sum(1); Jr[:, 3 + ch] = rc.sum(1)
                JJ[:, ch, 6:] = a[:, ch:ch + 1] * (Tc @ U[ch]); JJ[:, 3 + ch, 6:] = a[:, ch:ch + 1] * U1[ch]
                JJ[:, 6:, 6:] += (a[:, ch] ** 2)[:, None, None] * G[ch]; Jr[:, 6:] += a[:, ch:ch + 1] * (rc @ U[ch])
            JJ[:, 6:, :6] = JJ[:, :6, 6:].transpose(1, 2)
            dg = torch.diagonal(JJ, dim1=1, dim2=2)
            step = torch.linalg.solve(JJ + lam[:, None, None] * eye * dg[:, None, :], Jr)
            a2, b2, c2 = a + step[:, :3], b + step[:, 3:6], c + step[:, 6:]
            _, r2 = resid(a2, b2, c2); f2 = (r2 ** 2).sum((1, 2)); ok = f2 < f
            a = torch.where(ok[:, None], a2, a); b = torch.where(ok[:, None], b2, b); c = torch.where(ok[:, None], c2, c)
            f = torch.where(ok, f2, f); lam = torch.where(ok, (lam / 3).clamp_min(1e-9), lam * 10)
            T, r = resid(a, b, c)
        return a.clamp_min(1e-3).log(), b, c

    def fit_photometric(self, s, c, min_gain=0.01):
        """Closed-form per-channel gain/offset given appearance c: s ~ a (mu+Uc) + b."""
        T = self.template(c); Tm, Sm = T.mean(2, keepdim=True), s.mean(2, keepdim=True)
        a = (((T - Tm) * (s - Sm)).sum(2) / ((T - Tm) ** 2).sum(2)).clamp_min(min_gain)
        return a.log(), (Sm - a[:, :, None] * Tm)[:, :, 0]

    # ------------------------------------------------------------ projected appearance ("project-out")
    def project_appearance(self, s, prior=1.0):
        """Appearance by PCA projection of the normalized sample (ridge, same prior as the LS energy):
        c* = argmin ||N(s) - mu - U c||^2 + prior ||c/sigma||^2.  Returns N (B,3,P), c (B,k), r = N - mu - U c."""
        z = s - s.mean(2, keepdim=True); N = z / (z.pow(2).mean((1, 2), keepdim=True) + 1e-8).sqrt()
        Us = (self.U * self.sigma).reshape(-1, self.k)
        if not hasattr(self, "_proj_A") or self._proj_prior != prior:
            self._proj_A = torch.linalg.inv(Us.T @ Us + prior * torch.eye(self.k, device=s.device)) @ Us.T
            self._proj_prior = prior
        e = (N - self.mu[None]).reshape(len(N), -1)
        dc = e @ self._proj_A.T                       # sigma-scaled coefficients
        c = dc * self.sigma
        return N, c, N - self.template(c)

    def complete(self, I, pose, prior=1.0):
        """Full state for a pose: c by projection, gain/offset in closed form given c."""
        s = self.sample(I, pose)
        _, c, _ = self.project_appearance(s, prior)
        la, b = self.fit_photometric(s, c)
        return torch.cat([pose, la, b, c], 1)

    def proj_residual(self, I, pose, prior=1.0):
        """Regressor input in projected mode: r = N(s) - mu - U c*  (B,3,P)."""
        return self.project_appearance(self.sample(I, pose), prior)[2]

    def gt_state(self, I, box):
        """Ground-truth state: annotated box + LS-optimal appearance at that pose. box = [cx,cy,w,h]."""
        pose = torch.stack([box[:, 0], box[:, 1], box[:, 2].log(), box[:, 3].log()], 1)
        la, b, c = self.fit_appearance(self.sample(I, pose))
        return torch.cat([pose, la, b, c], 1)

    def init_state(self, I, pose):
        """Start of a fit: given pose, c = 0 and (a, b) from the mean template."""
        la, b = self.init_photometric(self.sample(I, pose))
        return torch.cat([pose, la, b, pose.new_zeros(len(pose), self.k)], 1)

    def energy(self, I, h, prior=0.0):
        r = self.residuals(I, h)[0]
        e = (r ** 2).mean((1, 2))
        return e + prior * ((h[:, 10:] / self.sigma) ** 2).sum(1) / (3 * self.P) if prior else e


# -------------------------------------------------------------------- perturbations
def perturb_pose(pose_gt, gen, t_max=0.3, s_max=0.25, asp_max=0.10):
    """Uniform translation in [-t_max, t_max] box sizes per axis, log-uniform scale in
    [1/(1+s_max), 1+s_max] (approx), aspect log-offset in [-asp_max, asp_max]."""
    B = len(pose_gt); dev = pose_gt.device
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen, device=dev)
    du, dv = r(-t_max, t_max), r(-t_max, t_max)
    ls = r(-math.log1p(s_max), math.log1p(s_max)); asp = r(-asp_max, asp_max)
    w, h = pose_gt[:, 2].exp(), pose_gt[:, 3].exp()
    return torch.stack([pose_gt[:, 0] + w * du, pose_gt[:, 1] + h * dv,
                        pose_gt[:, 2] + ls + asp / 2, pose_gt[:, 3] + ls - asp / 2], 1)


def box_iou(pose_a, pose_b):
    """IoU of axis-aligned boxes given as [cx, cy, lw, lh]."""
    def corners(p):
        w, h = p[:, 2].exp(), p[:, 3].exp()
        return p[:, 0] - w / 2, p[:, 1] - h / 2, p[:, 0] + w / 2, p[:, 1] + h / 2
    ax0, ay0, ax1, ay1 = corners(pose_a); bx0, by0, bx1, by1 = corners(pose_b)
    iw = (torch.minimum(ax1, bx1) - torch.maximum(ax0, bx0)).clamp_min(0)
    ih = (torch.minimum(ay1, by1) - torch.maximum(ay0, by0)).clamp_min(0)
    inter = iw * ih
    return inter / ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)


def load_split(name, device="cuda"):
    """Context crops of fit | val | heldout | test for the active split (LVPCA_SPLIT; legacy split if unset)."""
    d = splits.load_context(name)
    I = torch.tensor(d["images"], device=device).permute(0, 3, 1, 2).float() / 255
    return I, torch.tensor(d["box"], device=device, dtype=torch.float32)


# -------------------------------------------------------------------- direct LS reference fitter
def image_gradients(I):
    """Central-difference gradients (per pixel) of I (B,3,S,S), replicated at borders."""
    Ip = Fnn.pad(I, (1, 1, 1, 1), mode="replicate")
    Ix = (Ip[:, :, 1:-1, 2:] - Ip[:, :, 1:-1, :-2]) / 2
    Iy = (Ip[:, :, 2:, 1:-1] - Ip[:, :, :-2, 1:-1]) / 2
    return torch.cat([I, Ix, Iy], 1)


def residual_jacobian(aam, IG, h, prior=0.0, space="norm"):
    """Residual r (B, 3P[+k]) and Jacobian J (B, 3P[+k], D) w.r.t. the dimensionless
    correction d at d = 0 (h (+) d). IG = image_gradients(I). Pose columns use sampled
    image gradients (Lucas-Kanade style).
    space="img":  r = s - a(mu+Uc) - b          (degenerate: boxes can collapse onto flat regions)
    space="norm": r = (s - b)/a - (mu+Uc)       (free gain: degenerate, a -> infinity)
    space="nsample": r = N(s) - (mu+Uc), N = per-channel mean removal / pooled-std scaling
                  (classic AAM texture normalization; a, b columns are zero)"""
    pose, la, b, c = aam.split(h)
    g = aam.sample(IG, pose); s, sx, sy = g[:, :3], g[:, 3:6], g[:, 6:9]
    a = la.exp(); T = aam.template(c); B = len(h); P = aam.P; k = aam.k
    w, hh = h[:, 2].exp()[:, None, None], h[:, 3].exp()[:, None, None]
    u, v = aam.u[None, None], aam.v[None, None]
    J = h.new_zeros(B, 3, P, aam.D)
    if space == "img":
        r = s - a[:, :, None] * T - b[:, :, None]
        J[..., 0] = sx * w; J[..., 1] = sy * hh; J[..., 2] = sx * w * u; J[..., 3] = sy * hh * v
        for ch in range(3):
            J[:, ch, :, 4 + ch] = -a[:, ch:ch + 1] * T[:, ch]
            J[:, ch, :, 7 + ch] = -a[:, ch:ch + 1]
            J[:, ch, :, 10:] = -a[:, ch, None, None] * aam.U[ch][None] * aam.sigma[None, None]
    elif space == "nsample":
        # N(s) = (s - per-channel mean) / pooled std, the normalization used to build the basis
        z = s - s.mean(2, keepdim=True); sd = (z.pow(2).mean((1, 2), keepdim=True) + 1e-8).sqrt()
        N = z / sd; r = N - T; n = 3 * P
        def dN(ds):                                  # derivative of N along a sample direction ds
            dz = ds - ds.mean(2, keepdim=True)
            return (dz - N * (N * dz).sum((1, 2), keepdim=True) / n) / sd
        J[..., 0] = dN(sx * w); J[..., 1] = dN(sy * hh); J[..., 2] = dN(sx * w * u); J[..., 3] = dN(sy * hh * v)
        for ch in range(3):
            J[:, ch, :, 10:] = -aam.U[ch][None] * aam.sigma[None, None]
    else:
        ia = 1 / a[:, :, None]; sn = (s - b[:, :, None]) * ia
        r = sn - T
        J[..., 0] = sx * ia * w; J[..., 1] = sy * ia * hh; J[..., 2] = sx * ia * w * u; J[..., 3] = sy * ia * hh * v
        for ch in range(3):
            J[:, ch, :, 4 + ch] = -sn[:, ch]
            J[:, ch, :, 7 + ch] = -1.0
            J[:, ch, :, 10:] = -aam.U[ch][None] * aam.sigma[None, None]
    r = r.reshape(B, -1); J = J.reshape(B, 3 * P, aam.D)
    if prior:
        sp = math.sqrt(prior)
        r = torch.cat([r, sp * c / aam.sigma], 1)
        Jp = h.new_zeros(B, k, aam.D); Jp[:, :, 10:] = sp * torch.eye(k, device=h.device)
        J = torch.cat([J, Jp], 1)
    return r, J


def ls_fit(aam, I, h0, iters=50, prior=1e-2, space="nsample", return_history=False):
    """Levenberg-Marquardt on the full 30-dim state minimizing the LS energy
    ||r||^2 + prior*||c/sigma||^2 (r per `residual_jacobian`), per-sample adaptive damping.
    This is the direct least-squares reference fitter."""
    IG = image_gradients(I)
    h = h0.clone(); lam = torch.full((len(h),), 1e-2, device=h.device)
    r, J = residual_jacobian(aam, IG, h, prior, space); f = (r ** 2).sum(1)
    eye = torch.eye(aam.D, device=h.device); hist = [h.clone()]
    for _ in range(iters):
        JJ = J.transpose(1, 2) @ J; gvec = (J.transpose(1, 2) @ r[..., None])[..., 0]
        dg = torch.diagonal(JJ, dim1=1, dim2=2)
        step = -torch.linalg.solve(JJ + lam[:, None, None] * (eye * dg[:, None, :]) + 1e-8 * eye, gvec)
        h2 = aam.clamp(aam.apply(h, step))
        r2, J2 = residual_jacobian(aam, IG, h2, prior, space); f2 = (r2 ** 2).sum(1); ok = f2 < f
        h = torch.where(ok[:, None], h2, h); f = torch.where(ok, f2, f)
        r = torch.where(ok[:, None], r2, r); J = torch.where(ok[:, None, None], J2, J)
        lam = torch.where(ok, (lam / 3).clamp_min(1e-7), lam * 10)
        if return_history:
            hist.append(h.clone())
    if space == "nsample":       # keep the (prior-bounded) c; gain/offset in closed form at the final pose
        la, b = aam.fit_photometric(aam.sample(I, h[:, :4]), h[:, 10:])
        h = torch.cat([h[:, :4], la, b, h[:, 10:]], 1)
    return (h, hist) if return_history else h


def ls_target(aam, I, box, iters=60, prior=1.0):
    """Training/evaluation target: the least-squares optimum (sample-normalized energy)
    reached by LM started from the annotated box. Its residual is LS-stationary, so a
    regressor can predict exactly zero correction there."""
    return ls_fit(aam, I, aam.gt_state(I, box), iters=iters, prior=prior)


def profile_energy(aam, I, pose, prior=1.0, space="nsample"):
    """Energy at a fixed pose with the appearance latents optimized in closed form/LS.
    nsample: min_c ||N(s) - mu - U c||^2 + prior ||c/sigma||^2 (mean over pixels).
    img:     min_{a,b,c} ||s - a(mu+Uc) - b||^2 (mean over pixels)."""
    s = aam.sample(I, pose)
    if space == "img":
        la, b, c = aam.fit_appearance(s, iters=15)
        r = s - la.exp()[:, :, None] * aam.template(c) - b[:, :, None]
        return (r ** 2).mean((1, 2))
    z = s - s.mean(2, keepdim=True); N = z / (z.pow(2).mean((1, 2), keepdim=True) + 1e-8).sqrt()
    Us = (aam.U * aam.sigma).reshape(-1, aam.k)                       # columns: sigma-scaled PCs
    A = Us.T @ Us + prior * torch.eye(aam.k, device=I.device)
    e = (N - aam.mu[None]).reshape(len(N), -1)
    d = torch.linalg.solve(A, (e @ Us).T).T
    r = e - d @ Us.T
    return ((r ** 2).sum(1) + prior * (d ** 2).sum(1)) / e.shape[1]
