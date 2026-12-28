"""Projected-appearance AAM fitting on early DINOv3 ConvNeXt features (or, with LVPCA_FEAT=yolo, YOLOv8s trunk features).

Feature generator: stem (4x4/4 conv + LN) + stage 0 (3 ConvNeXt blocks) of
dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth, applied to the 160x160 context crop
upsampled 2x (320x320, ImageNet normalization) -> 80x80x192, i.e. one feature pixel = 2 crop px.
A channel PCA (192 -> NCH) fitted on feature pixels inside training boxes is applied as a 1x1 map.
Because the 80x80 map spans the same extent as the crop, grid_sample with the crop's normalized
coordinates (align_corners=False) samples the feature at the same image location.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
import splits
OUT = splits.OUT                    # dataset root (LVPCA_DATASET)


def split_parts():
    """fit/val/test, plus the held-out fold when a CV split is active."""
    return ["fit", "val", "test"] + (["heldout"] if splits.current() is not None else [])
CKPT = RP.DINOV3
# Feature backbone switch: LVPCA_FEAT=dinov3 (default; ConvNeXt-L stem + stage 0, 192 ch, 80x80 on the 2x crop) or yolo
# (the trunk of the proposal network, YOLOv8s layers 0-4, of partition k = active split k; 128 ch, 40x40 on the 2x
# crop; tmpl30_yolo.YoloFront). Files and run folders of the yolo backbone carry the suffix "_yolo".
FEAT = os.environ.get("LVPCA_FEAT", "dinov3")
SFX = "" if FEAT == "dinov3" else "_" + FEAT


def make_front(device="cuda"):
    if FEAT in ("yolo", "yolop"):                          # yolop: the proposal trunk retrained here (PROP_RUNS)
        import sys
        ws = os.environ.get("TMPL30_HOME", RP.DETECTOR)
        if ws not in sys.path:
            sys.path.insert(0, ws)
        from tmpl30_yolo import YoloFront
        k = splits.current()
        return YoloFront(0 if k is None else k).to(device)
    return FrontEnd().to(device)
NCH = 32
MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__(); self.weight = nn.Parameter(torch.ones(c)); self.bias = nn.Parameter(torch.zeros(c)); self.eps = eps

    def forward(self, x):
        return Fnn.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2], self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dwconv = nn.Conv2d(c, c, 7, padding=3, groups=c); self.norm = nn.LayerNorm(c, eps=1e-6)
        self.pwconv1 = nn.Linear(c, 4 * c); self.pwconv2 = nn.Linear(4 * c, c); self.gamma = nn.Parameter(torch.ones(c))

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)
        y = self.gamma * self.pwconv2(Fnn.gelu(self.pwconv1(self.norm(y))))
        return x + y.permute(0, 3, 1, 2)


class FrontEnd(nn.Module):
    """ConvNeXt stem + stage 0 (the first convolution layers of DINOv3 ConvNeXt-L)."""
    def __init__(self, ckpt=CKPT, n_blocks=3):
        super().__init__()
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        self.stem = nn.Sequential(nn.Conv2d(3, 192, 4, stride=4), LayerNorm2d(192))
        self.blocks = nn.Sequential(*[Block(192) for _ in range(n_blocks)])
        own = {"stem.0.weight": sd["downsample_layers.0.0.weight"], "stem.0.bias": sd["downsample_layers.0.0.bias"],
               "stem.1.weight": sd["downsample_layers.0.1.weight"], "stem.1.bias": sd["downsample_layers.0.1.bias"]}
        for i in range(n_blocks):
            for k in ["dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pwconv1.weight", "pwconv1.bias",
                      "pwconv2.weight", "pwconv2.bias", "gamma"]:
                own[f"blocks.{i}.{k}"] = sd[f"stages.0.{i}.{k}"]
        self.load_state_dict(own)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, I, up=2):
        """I (B,3,S,S) in [0,1] -> (B,192,S*up/4,S*up/4)."""
        x = Fnn.interpolate(I, scale_factor=up, mode="bicubic", align_corners=False).clamp(0, 1)
        return self.blocks(self.stem((x - self.mean) / self.std))


def box_pixel_mask(box, size, stride=2.0):
    """Boolean (B,size,size) mask of feature pixels whose centers fall inside the boxes (crop coords)."""
    c = (torch.arange(size, device=box.device) + 0.5) * stride
    inx = (c[None] >= (box[:, 0] - box[:, 2] / 2)[:, None]) & (c[None] <= (box[:, 0] + box[:, 2] / 2)[:, None])
    iny = (c[None] >= (box[:, 1] - box[:, 3] / 2)[:, None]) & (c[None] <= (box[:, 1] + box[:, 3] / 2)[:, None])
    return iny[:, :, None] & inx[:, None, :]


def build_feature_maps(nch=NCH, bs=32, device="cuda"):
    from aam_model import load_split
    fe = make_front(device)
    raw = {}
    for sp in split_parts():
        I, B = load_split(sp, device)
        raw[sp] = (torch.cat([fe(I[i:i + bs]).half() for i in range(0, len(I), bs)]), B)
    F, B = raw["fit"]
    S = splits.load_context("test")["images"].shape[1]       # crop side (px)
    m = box_pixel_mask(B, F.shape[-1], stride=S / F.shape[-1])
    X = F.float().permute(0, 2, 3, 1)[m]                         # (Npix, 192) feature pixels inside training boxes
    mu = X.mean(0); U, S, Vt = torch.linalg.svd(X - mu, full_matrices=False)
    ev = S ** 2 / (len(X) - 1)
    W = Vt[:nch]                                                  # (nch, 192)
    out = {"mean": mu.cpu(), "W": W.cpu(), "eigenvalues": ev.cpu(), "n_pix": len(X)}
    for sp, (Fm, _) in raw.items():
        out[sp] = torch.cat([torch.einsum("bchw,kc->bkhw", Fm[i:i + 128].float() - mu[None, :, None, None], W).half().cpu()
                             for i in range(0, len(Fm), 128)])      # chunked: the full float projection can exceed GPU memory
    torch.save(out, splits.path(f"feat_maps{SFX}.pt"))
    return out



# ---------------------------------------------------------------- canonical feature patches + appearance models
PH, PW = 26, 24          # feature patch grid (half the 51x48 pixel patch)
K = 20


class FeatSpace(nn.Module):
    """Warp + mask + per-patch normalization for feature maps (B,C,80,80) in crop coordinates."""
    def __init__(self, ph=PH, pw=PW, device="cuda", margin=0.0):
        """margin > 0 (inverted-triangle signs only): sample an enlarged frame at the same resolution per box unit,
        masked by the triangle enlarged about its centroid by 1 + margin (margin_band.margin_mask)."""
        super().__init__()
        sc = 1.0
        if margin > 0:
            from margin_band import margin_mask
            mask, sc = margin_mask(margin, pw=pw, ph=ph); ph, pw = mask.shape
        else:
            from photometric_pca import sign_mask
            mask = sign_mask(ph, pw)             # ellipse (circular signs) or inverted triangle (yield)
        self.margin = margin
        self.register_buffer("mask", torch.tensor(mask))
        iy, ix = np.nonzero(mask)
        self.register_buffer("u", torch.tensor(((ix + 0.5) / pw - 0.5) * sc, dtype=torch.float32))
        self.register_buffer("v", torch.tensor(((iy + 0.5) / ph - 0.5) * sc, dtype=torch.float32))
        self.ph, self.pw, self.P = ph, pw, int(mask.sum())
        self.to(device)

    def sample(self, Fm, pose, S=160.0):
        """Fm (B,C,80,80); pose (B,4)=[cx,cy,lw,lh] in crop px -> (B,C,P)."""
        cx, cy, lw, lh = pose.unbind(1)
        x = cx[:, None] + lw.exp()[:, None] * self.u[None]; y = cy[:, None] + lh.exp()[:, None] * self.v[None]
        grid = torch.stack([2 * x / S - 1, 2 * y / S - 1], -1)[:, None]
        return Fnn.grid_sample(Fm.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]

    @staticmethod
    def normalize(f):
        z = f - f.mean(2, keepdim=True)
        return z / (z.pow(2).mean((1, 2), keepdim=True) + 1e-8).sqrt()

    def to_image(self, x):
        out = x.new_zeros(x.shape[0], x.shape[1], self.ph, self.pw); out[:, :, self.mask] = x; return out


class PCAAppearance(nn.Module):
    """Linear autoencoder: ridge projection onto the top-K PCA basis of normalized aligned patches."""
    def __init__(self, Ntrain, k=K, prior=1.0):
        super().__init__()
        n, C, P = Ntrain.shape
        X = Ntrain.reshape(n, -1); mu = X.mean(0)
        _, S, Vt = torch.linalg.svd(X - mu, full_matrices=False)
        sig = S[:k] / math.sqrt(n - 1); Us = (Vt[:k].T * sig)            # sigma-scaled columns (D,k)
        self.register_buffer("mu", mu); self.register_buffer("Us", Us); self.register_buffer("sigma", sig)
        self.register_buffer("A", torch.linalg.inv(Us.T @ Us + prior * torch.eye(k, device=X.device)) @ Us.T)
        self.register_buffer("ev", S ** 2 / (n - 1)); self.shape = (C, P)

    def encode(self, N):
        return (N.reshape(len(N), -1) - self.mu) @ self.A.T

    def decode(self, z):
        return (self.mu + z @ self.Us.T).reshape(len(z), *self.shape)

    def forward(self, N):
        return self.decode(self.encode(N))


class ConvAE(nn.Module):
    """Nonlinear autoencoder on masked normalized feature patches (C,26,24) with a K-dim code."""
    def __init__(self, space, C=NCH, k=K, w=64):
        super().__init__()
        self.space = space; self.C = C
        act = nn.GELU
        self.enc = nn.Sequential(nn.Conv2d(C, w, 3, padding=1), act(), nn.Conv2d(w, w, 3, stride=2, padding=1), act(),
                                 nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), act())          # -> (2w,7,6)
        self.fc_e = nn.Linear(2 * w * 7 * 6, k); self.fc_d = nn.Linear(k, 2 * w * 7 * 6)
        self.dec = nn.Sequential(act(), nn.ConvTranspose2d(2 * w, w, 4, stride=2, padding=1), act(),       # 14x12
                                 nn.ConvTranspose2d(w, w, 4, stride=2, padding=1), act(),                  # 28x24
                                 nn.Conv2d(w, C, 3, padding=1))
        self.w = w

    def encode(self, N):
        return self.fc_e(self.enc(self.space.to_image(N)).flatten(1))

    def decode(self, z):
        x = self.dec(self.fc_d(z).view(len(z), 2 * self.w, 7, 6))[:, :, :self.space.ph, :self.space.pw]
        return x[:, :, self.space.mask]

    def forward(self, N):
        return self.decode(self.encode(N))


def aligned_patches(space, Fm, h, jitter=0.0, gen=None):
    pose = h[:, :4].clone()
    if jitter:
        r = lambda: (torch.rand(len(pose), generator=gen, device=pose.device) * 2 - 1) * jitter
        pose[:, 0] += r() * pose[:, 2].exp(); pose[:, 1] += r() * pose[:, 3].exp(); pose[:, 2] += r(); pose[:, 3] += r()
    return space.normalize(space.sample(Fm, pose))


def train_ae(space, Ff, hf, Fv, hv, steps=6000, bs=64, lr=1e-3, jitter=0.02, seed=0, log=print):
    torch.manual_seed(seed); g = torch.Generator(device=Ff.device).manual_seed(seed)
    ae = ConvAE(space).to(Ff.device); opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Nv = aligned_patches(space, Fv, hv)
    best = (1e9, None, 0)
    for it in range(1, steps + 1):
        idx = torch.randint(len(Ff), (bs,), generator=g, device=Ff.device)
        N = aligned_patches(space, Ff[idx], hf[idx], jitter, g)
        loss = (ae(N) - N).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0:
            with torch.no_grad():
                v = float((ae(Nv) - Nv).pow(2).mean())
            if v < best[0]:
                best = (v, {k_: t.detach().clone() for k_, t in ae.state_dict().items()}, it)
            if it % 1000 == 0:
                log(f"AE it {it}: train {float(loss):.4f} val {v:.4f}")
    ae.load_state_dict(best[1]); ae.eval()
    return ae, best[0], best[2]


def load_feature_data(device="cuda", poses="ls"):
    """poses: "ls" (LS targets; margin-band LS when config.LS_MARGIN > 0) or "gt" (annotation boxes)."""
    fm = torch.load(splits.path(f"feat_maps{SFX}.pt"))
    T = torch.load(splits.path("aam_targets.pt"))
    return {sp: (fm[sp].to(device), T[sp][poses].to(device)) for sp in split_parts()}


def build_appearance_models(device="cuda", log=print, with_ae=True):
    D = load_feature_data(device); space = FeatSpace(device=device)
    Nf = aligned_patches(space, *D["fit"])
    pca = PCAAppearance(Nf).to(device)
    ae, vbest, it = train_ae(space, *D["fit"], *D["val"], log=log) if with_ae else (None, None, None)
    torch.save(dict(pca=pca.state_dict(), pca_shape=pca.shape, ae=ae.state_dict() if ae is not None else None, ae_val=vbest, ae_it=it),
               splits.path(f"feat_appearance{SFX}.pt"))
    return space, pca, ae


def load_appearance_models(device="cuda", poses="ls", margin=0.0, bg="none"):
    """The feature PCA is refit here from fit-part features sampled at `poses` ("ls" or "gt"), with the plain sign
    mask (margin = 0) or the margin-band mask over an enlarged frame (margin > 0)."""
    D = load_feature_data(device, poses); space = FeatSpace(device=device, margin=margin)
    if bg != "none":            # least squares inside the sign, descriptive background model in the band (bg_appearance.py)
        from bg_appearance import HybridAppearance
        pca = HybridAppearance(space, *D["fit"], bg).to(device)
    else:
        pca = PCAAppearance(aligned_patches(space, *D["fit"])).to(device)
    ck = torch.load(splits.path(f"feat_appearance{SFX}.pt"))
    ae = None
    if ck.get("ae") is not None:          # the speed-limit study builds no AE
        ae = ConvAE(space).to(device); ae.load_state_dict(ck["ae"]); ae.eval().requires_grad_(False)
    return D, space, pca, ae



# ---------------------------------------------------------------- pose-only fitters on feature residuals
RUNS = splits.runs_dir("feat_runs" + SFX)          # outputs/feat_runs, or outputs/splits/k{k}/feat_runs
PERT_TRAIN = (0.30, 0.25, 0.10)
STEP_M = 0.5


def apply_pose(p, d):
    w, h = p[:, 2:3].exp(), p[:, 3:4].exp()
    return torch.cat([p[:, :1] + w * d[:, :1], p[:, 1:2] + h * d[:, 1:2], p[:, 2:4] + d[:, 2:4]], 1)


def pose_error(p, t):
    w, h = t[:, 2:3].exp(), t[:, 3:4].exp()
    return torch.cat([(p[:, :1] - t[:, :1]) / w, (p[:, 1:2] - t[:, 1:2]) / h, p[:, 2:4] - t[:, 2:4]], 1)


def pose_correction(p, t):
    w, h = p[:, 2:3].exp(), p[:, 3:4].exp()
    return torch.cat([(t[:, :1] - p[:, :1]) / w, (t[:, 1:2] - p[:, 1:2]) / h, t[:, 2:4] - p[:, 2:4]], 1)


def clamp_pose(p, S=160.0):
    return torch.cat([p[:, :2].clamp(-S, 2 * S), p[:, 2:4].clamp(math.log(4.0), math.log(400.0))], 1)


class FeatRegressor(nn.Module):
    def __init__(self, C=NCH, w=64, ph=PH, pw=PW):
        super().__init__()
        act = nn.GELU
        o = lambda n: (n - 1) // 2 + 1                       # 3x3, stride 2, padding 1
        oh, ow = o(o(ph)), o(o(pw))                          # 7 x 6 for the standard 26 x 24 grid
        self.net = nn.Sequential(nn.Conv2d(C, w, 3, padding=1), act(), nn.Conv2d(w, w, 3, stride=2, padding=1), act(),
                                 nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), act())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * w * oh * ow, 256), act(), nn.Linear(256, 4))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return self.head(self.net(x))


class LinearFeatRegressor(nn.Module):
    """d = A vec(r) + b on the masked residual (C x P inputs), as in the classic AAM."""
    def __init__(self, space, C=NCH):
        super().__init__()
        self.register_buffer("mask", space.mask.clone())
        self.lin = nn.Linear(C * space.P, 4)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return self.lin(x[:, :, self.mask].reshape(len(x), -1))


class FeatFitter(nn.Module):
    """p_{t+1} = clamp(p_t (+) m tanh(R(r(p_t))/m)),  r = N(f(p)) - proj(N(f(p)))."""
    def __init__(self, space, app, reg="cnn"):
        super().__init__()
        self.space, self.app = space, app
        self.reg = FeatRegressor(ph=space.ph, pw=space.pw) if reg == "cnn" else LinearFeatRegressor(space)

    def residual(self, Fm, p):
        if hasattr(self.app, "residual_from"):          # hybrid sign / background appearance
            return self.app.residual_from(self.space.sample(Fm, p))
        N = self.space.normalize(self.space.sample(Fm, p))
        return N - self.app(N)

    def predict(self, Fm, p):
        return self.reg(self.space.to_image(self.residual(Fm, p)))

    def step(self, Fm, p):
        d = STEP_M * torch.tanh(self.predict(Fm, p) / STEP_M)
        return clamp_pose(apply_pose(p, d)), d


def make_fitter(app_name, space, pca, ae, reg="cnn"):
    f = FeatFitter(space, pca if app_name == "pca" else ae, reg).to(space.mask.device)
    for prm in f.app.parameters():
        prm.requires_grad_(False)
    return f


def perturb(t, gen, pert=PERT_TRAIN):
    from aam_model import perturb_pose
    return perturb_pose(t, gen, *pert)


@torch.no_grad()
def run_dyn(fit, Fm, p, T, rec=(10, 100)):
    out = {}
    for t in range(1, T + 1):
        p, _ = fit.step(Fm, p)
        if t in rec:
            out[t] = p
    return out


def val_scores(fit, Fv, tv, p0v):
    from aam_model import box_iou
    idx = torch.arange(len(p0v), device=p0v.device) % len(Fv)
    r = run_dyn(fit, Fv[idx], p0v, 100)
    return {t: (float(box_iou(r[t], tv[idx]).mean()), float((box_iou(r[t], tv[idx]) >= 0.8).float().mean())) for t in r}


def phi(fit, Fm, p_star, z):
    pn, _ = fit.step(Fm, apply_pose(p_star, z))
    return pose_correction(p_star, pn)


# ---------------------------------------------------------------- classic AAM (Cootes et al. 1998) on features
PERT_SMALL = (0.10, 0.10, 0.05)


class ClassicSearch:
    """AAM search with the linear regressor: try d, 1.5d, 0.5d, 0.25d and accept the first step that
    lowers the feature-residual energy ||N - proj(N)||^2; otherwise keep the state."""
    def __init__(self, fit, steps=(1.0, 1.5, 0.5, 0.25)):
        self.fit, self.steps = fit, steps

    def energy(self, Fm, p):
        return self.fit.residual(Fm, p).pow(2).mean((1, 2))

    def step(self, Fm, p):
        d = self.fit.predict(Fm, p); E = self.energy(Fm, p)
        done = torch.zeros(len(p), dtype=torch.bool, device=p.device); pn = p.clone()
        for k in self.steps:
            pk = clamp_pose(apply_pose(p, k * d)); acc = (self.energy(Fm, pk) < E) & ~done
            pn[acc] = pk[acc]; done |= acc
        return pn, pose_correction(p, pn)


@torch.no_grad()
def train_classic(app_name, seed, n_per=20, log=print):
    """Ridge regression of the pose correction on the projected feature residual, from random
    perturbations of the training targets; perturbation range and ridge chosen on inner val (search, T=20)."""
    from aam_model import box_iou
    D, space, pca, ae = load_appearance_models()
    (Ff, tf), (Fv, tv) = D["fit"], D["val"]; tf, tv = tf[:, :4], tv[:, :4]
    fit = make_fitter(app_name, space, pca, ae, "linear")
    g = torch.Generator(device=Ff.device).manual_seed(seed)
    gv = torch.Generator(device=Ff.device).manual_seed(1234)
    iv = torch.arange(4 * len(Fv), device=Fv.device) % len(Fv); p0v = perturb(tv[iv], gv)
    best = None
    for pert_name, pert in [("small", PERT_SMALL), ("train", PERT_TRAIN)]:
        G = XtY = None; xs = ys = 0; n = 0
        for _ in range(n_per):        # accumulate centered normal equations in float64-safe chunks
            p0 = perturb(tf, g, pert)
            X = fit.residual(Ff, p0).reshape(len(Ff), -1).double(); Y = pose_correction(p0, tf).double()
            G = X.T @ X if G is None else G + X.T @ X; XtY = X.T @ Y if XtY is None else XtY + X.T @ Y
            xs = xs + X.sum(0); ys = ys + Y.sum(0); n += len(X)
        xm, ym = xs / n, ys / n
        G = (G - n * torch.outer(xm, xm)).float(); XtY = (XtY - n * torch.outer(xm, ym)).float()
        tr = torch.trace(G) / G.shape[0]; I = torch.eye(G.shape[0], device=G.device)
        for lam in [1e-2, 1e-1, 1.0, 10.0, 100.0]:
            A = torch.linalg.solve(G + lam * tr * I, XtY)
            fit.reg.lin.weight.copy_(A.T); fit.reg.lin.bias.copy_((ym - xm.double() @ A.double()).float())
            srch = ClassicSearch(fit); p = p0v
            for _ in range(20):
                p, _ = srch.step(Fv[iv], p)
            iou = box_iou(p, tv[iv]); vi, vs = float(iou.mean()), float((iou >= 0.8).float().mean())
            log(f"classic/{app_name} s{seed} pert={pert_name} lam={lam:g}: val IoU@20 {vi:.3f} succ {vs:.3f}")
            if best is None or vi > best[0]:
                best = (vi, vs, pert_name, lam, {k: v.detach().clone() for k, v in fit.reg.state_dict().items()})
        del G, I
    return best


def train_fitter(app_name, method, seed, steps=3000, bs=64, T=10, K=20, lr=1e-4, clip=1.0, warm=200,
                 lam_fp=1.0, lam_lcp=10.0, lcp_lambda=0.9, init=None, reg="cnn", target="ls", app_poses="ls", app_margin=0.0, app_bg="none", log=print):
    """target: "ls" (least-squares targets, default) or "gt" (annotation boxes) as the poses the fitter is trained to reach."""
    D, space, pca, ae = load_appearance_models(poses=app_poses, margin=app_margin, bg=app_bg)
    (Ff, tf), (Fv, tv) = D["fit"], D["val"]
    if target == "gt":
        Tt = torch.load(splits.path("aam_targets.pt")); tf, tv = Tt["fit"]["gt"].to(Ff.device), Tt["val"]["gt"].to(Fv.device)
        assert len(tf) == len(Ff) and len(tv) == len(Fv)
    tf, tv = tf[:, :4], tv[:, :4]
    torch.manual_seed(seed)
    fit = make_fitter(app_name, space, pca, ae, reg)
    if init is not None:
        fit.reg.load_state_dict(init)
    opt = torch.optim.Adam(fit.reg.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm if warm else 1.0)
                                              * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    g = torch.Generator(device=Ff.device).manual_seed(seed)
    gv = torch.Generator(device=Ff.device).manual_seed(1234)
    iv = torch.arange(4 * len(Fv), device=Fv.device) % len(Fv); p0v = perturb(tv[iv], gv)
    wt = torch.arange(1, T + 1, device=Ff.device, dtype=torch.float32); wt = wt / wt.sum()
    best, best100, hist, terms = None, None, [], []
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for it in range(1, steps + 1):
        idx = torch.randint(len(Ff), (bs,), generator=g, device=Ff.device)
        Fb, tb = Ff[idx], tf[idx]; p = perturb(tb, g)
        opt.zero_grad(set_to_none=True)
        L_fp = lam_fp * fit.predict(Fb, tb).pow(2).sum(1).mean()
        if method == "bptt":
            L = 0.0
            for t in range(T):
                p, _ = fit.step(Fb, p); L = L + wt[t] * pose_error(p, tb).pow(2).sum(1).mean()
            (L + L_fp).backward(); used = K
        else:
            with torch.no_grad():
                for _ in range(50):
                    p, d = fit.step(Fb, p)
                    if d.abs().max() < 1e-4:
                        break
            ps = p.detach()
            z = torch.zeros_like(ps, requires_grad=True)
            L = pose_error(apply_pose(ps, z), tb).pow(2).sum(1).mean()
            gz = torch.autograd.grad(L, z)[0]
            z2 = torch.zeros_like(ps, requires_grad=True); out = phi(fit, Fb, ps, z2)
            v, s = gz, gz.clone(); used = K
            for k in range(K):
                v = torch.autograd.grad(out, z2, v, retain_graph=True)[0]
                if not torch.isfinite(v).all() or v.norm() > 10 * gz.norm():
                    used = k; break
                s = s + v
            prm = list(fit.reg.parameters())
            for q, gq in zip(prm, torch.autograd.grad(out, prm, s, allow_unused=True)):
                if gq is not None:
                    q.grad = gq
            extra = L_fp
            if method == "crbp":
                z3 = torch.zeros_like(ps, requires_grad=True); o3 = phi(fit, Fb, ps, z3)
                u = torch.autograd.grad(o3, z3, torch.ones_like(o3), create_graph=True)[0]
                extra = extra + lam_lcp * ((u - lcp_lambda).clamp_min(0) ** 2).sum(1).mean()
            extra.backward()
        torch.nn.utils.clip_grad_norm_(fit.reg.parameters(), clip)
        opt.step(); sched.step(); terms.append(used)
        if it % 250 == 0 or it == steps:
            vs = val_scores(fit, Fv, tv, p0v)
            hist.append(dict(it=it, loss=float(L), fp=float(L_fp), val_iou=vs[10][0], val_succ=vs[10][1],
                             val_iou100=vs[100][0], val_succ100=vs[100][1], neumann_terms=float(np.mean(terms[-250:])),
                             sec=time.time() - t0))
            log(f"{method}/{app_name} s{seed} it {it}: loss {float(L):.4f} fp {float(L_fp):.4f} | val@10 {vs[10][0]:.3f}/{vs[10][1]:.3f} "
                f"@100 {vs[100][0]:.3f}/{vs[100][1]:.3f} | neumann {np.mean(terms[-250:]):.1f}")
            sd = {k_: t_.detach().clone() for k_, t_ in fit.reg.state_dict().items()}
            if best is None or vs[10][0] > best[0]:
                best = (vs[10][0], it, sd)
            if best100 is None or vs[100][0] > best100[0]:
                best100 = (vs[100][0], it, sd)
    cost = dict(sec_per_step=(time.time() - t0) / steps, peak_mem_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    return best, best100, hist, cost


def main_train(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", choices=["pca", "ae"], required=True)
    ap.add_argument("--method", choices=["classic", "bptt", "rbp", "crbp"], required=True)
    ap.add_argument("--reg", choices=["cnn", "linear"], default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init_from", choices=["none", "bptt", "classic"], default="none")
    ap.add_argument("--tag", default="")
    ap.add_argument("--target", choices=["ls", "gt"], default="ls")
    ap.add_argument("--app_poses", choices=["ls", "gt"], default="ls")
    ap.add_argument("--app_margin", type=float, default=0.0)
    ap.add_argument("--app_bg", choices=["none", "gauss", "homog"], default="none")
    a = ap.parse_args(argv)
    os.makedirs(RUNS, exist_ok=True)
    rg = "linear_" if (a.reg == "linear" or a.method == "classic") else ""     # CNN names unchanged
    name = f"{a.method}_{rg}{a.app}_s{a.seed}" + ("_ftbptt" if a.init_from == "bptt" else "") + a.tag
    logf = open(os.path.join(RUNS, name + ".log"), "w")
    log = lambda m: (print(m, flush=True), logf.write(m + "\n"), logf.flush())
    if a.method == "classic":
        vi, vs, pert, lam, sd = train_classic(a.app, a.seed, log=log)
        torch.save(dict(app=a.app, method="classic", reg="linear", seed=a.seed, state_dict=sd, val_iou=vi, val_succ=vs,
                        pert=pert, ridge=lam), os.path.join(RUNS, name + ".pt"))
        log(f"saved {name}: val IoU@20 (search) {vi:.3f}, pert {pert}, ridge {lam:g}"); return
    init = None
    if a.init_from == "bptt":
        init = torch.load(os.path.join(RUNS, f"bptt_{rg}{a.app}_s{a.seed}{a.tag}.pt"))["state_dict"]
    elif a.init_from == "classic":
        init = torch.load(os.path.join(RUNS, f"classic_linear_{a.app}_s{a.seed}.pt"))["state_dict"]
    best, best100, hist, cost = train_fitter(a.app, a.method, a.seed, steps=a.steps, lr=a.lr, init=init, reg=a.reg,
                                             warm=0 if a.init_from == "bptt" else 200, target=a.target, app_poses=a.app_poses, app_margin=a.app_margin, app_bg=a.app_bg, log=log)
    torch.save(dict(app=a.app, method=a.method, reg=a.reg, seed=a.seed, init_from=a.init_from, state_dict=best[2],
                    val_iou=best[0], best_it=best[1], state_dict_sel100=best100[2], val_iou100_sel100=best100[0],
                    best_it_sel100=best100[1], history=hist, cost=cost, lr=a.lr, target=a.target, app_poses=a.app_poses, app_margin=a.app_margin, app_bg=a.app_bg), os.path.join(RUNS, name + ".pt"))
    log(f"saved {name}: val IoU@10 {best[0]:.3f} (it {best[1]})")


if __name__ == "__main__":
    import sys
    main_train(sys.argv[1:])
