"""Inference-only fused implementation of the three family templates (same model, fewer kernel launches).

FusedFamilies(fits) evaluates the three family fitters of tmpl30_fit.load_fits as one batch:
  * every family is sampled on the full 26x24 grid; a family's mask enters as weights, and its PCA basis (mu, A, Us)
    is embedded in the full C x 624 layout with zeros outside the mask, so masked-out points carry zero residual;
    normalization uses the masked mean and variance (identical to FeatSpace.normalize on the masked points);
  * the three CNN regressors (same architecture, different weights) become grouped convolutions (groups=3) and
    batched matrix products;
  * no boolean indexing (no host synchronization), static shapes.
run(Fm, p0) performs STEPS iterations p <- clamp(p (+) m tanh(R(r(p))/m)) for the three families from the same start
and returns the final poses (3,4), the last steps (3,4), and the residual energies at the start and at the end (3,).
GraphRunner wraps a function of static-shape CUDA tensors in a CUDA graph (inputs copied into static buffers).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import numpy as np, torch, torch.nn.functional as F
import feat_aam as FA
from tmpl30_space import PH, PW


class FusedFamilies(torch.nn.Module):
    def __init__(self, fits, steps=20):
        super().__init__()
        self.steps = steps; G = len(fits)
        P = PH * PW
        iy, ix = np.mgrid[0:PH, 0:PW]
        self.register_buffer("u", torch.tensor(((ix + 0.5) / PW - 0.5).ravel(), dtype=torch.float32))
        self.register_buffer("v", torch.tensor(((iy + 0.5) / PH - 0.5).ravel(), dtype=torch.float32))
        dev = fits[0].space.mask.device
        C = fits[0].app.shape[0]; k = fits[0].app.A.shape[0]; self.C, self.k, self.G = C, k, G
        m = torch.zeros(G, P, device=dev); mu = torch.zeros(G, C, P, device=dev)
        A = torch.zeros(G, k, C, P, device=dev); Us = torch.zeros(G, C, P, k, device=dev)
        for g, f in enumerate(fits):
            idx = torch.nonzero(f.space.mask.reshape(-1))[:, 0]; Pf = len(idx)
            m[g, idx] = 1
            mu[g][:, idx] = f.app.mu.reshape(C, Pf)
            A[g][:, :, idx] = f.app.A.reshape(k, C, Pf)
            Us[g][:, idx, :] = f.app.Us.reshape(C, Pf, k)
        self.register_buffer("m", m); self.register_buffer("Pm", m.sum(1))
        self.register_buffer("mu", mu.reshape(G, C * P)); self.register_buffer("A", A.reshape(G, k, C * P))
        self.register_buffer("Us", Us.reshape(G, C * P, k))
        # grouped regressors
        nets = [f.reg.net for f in fits]; heads = [f.reg.head for f in fits]
        self.convs = []
        for li in (0, 2, 4):
            W = torch.cat([n[li].weight for n in nets]); b = torch.cat([n[li].bias for n in nets])
            self.register_buffer(f"cw{li}", W.detach().clone()); self.register_buffer(f"cb{li}", b.detach().clone())
            self.convs.append((f"cw{li}", f"cb{li}", nets[0][li].stride, nets[0][li].padding))
        self.register_buffer("l1w", torch.stack([h[1].weight.T for h in heads]).detach().clone())   # (G, D, 256)
        self.register_buffer("l1b", torch.stack([h[1].bias for h in heads])[:, None].detach().clone())
        self.register_buffer("l2w", torch.stack([h[3].weight.T for h in heads]).detach().clone())   # (G, 256, 4)
        self.register_buffer("l2b", torch.stack([h[3].bias for h in heads])[:, None].detach().clone())

    def residual(self, Fm, p):
        """Fm (1,C,H,W); p (G,4) -> masked residual (G,C,P) (zero outside each mask)."""
        cx, cy, lw, lh = p.unbind(1)
        x = cx[:, None] + lw.exp()[:, None] * self.u[None]; y = cy[:, None] + lh.exp()[:, None] * self.v[None]
        grid = torch.stack([2 * x / 160.0 - 1, 2 * y / 160.0 - 1], -1)[:, None]
        f = F.grid_sample(Fm.expand(self.G, -1, -1, -1), grid, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]
        m = self.m[:, None]                                                      # (G,1,P)
        mean = (f * m).sum(2, keepdim=True) / self.Pm[:, None, None]
        z = (f - mean) * m
        N = z / ((z * z).sum((1, 2), keepdim=True) / (self.C * self.Pm[:, None, None]) + 1e-8).sqrt()
        Nf = N.reshape(self.G, 1, -1)
        code = torch.bmm(Nf - self.mu[:, None], self.A.transpose(1, 2))           # (G,1,k)
        rec = self.mu[:, None] + torch.bmm(code, self.Us.transpose(1, 2))         # (G,1,C*P)
        return (Nf - rec).reshape(self.G, self.C, -1)                            # mu, Us are zero outside the mask

    def energy(self, r):
        return (r * r).sum((1, 2)) / (self.C * self.Pm)

    def predict(self, r):
        x = r.reshape(1, self.G * self.C, PH, PW)
        for wn, bn, s, pd in self.convs:
            x = F.gelu(F.conv2d(x, getattr(self, wn), getattr(self, bn), stride=s, padding=pd, groups=self.G))
        x = x.reshape(self.G, 1, -1)
        x = F.gelu(torch.bmm(x, self.l1w) + self.l1b)
        return (torch.bmm(x, self.l2w) + self.l2b)[:, 0]

    def run(self, Fm, p0):
        """Fm (1,C,H,W); p0 (1,4) -> p (G,4), d (G,4), E0 (G,), ET (G,)."""
        p = p0.expand(self.G, -1).contiguous()
        r = self.residual(Fm, p); E0 = self.energy(r); d = torch.zeros_like(p)
        for t in range(self.steps):
            d = FA.STEP_M * torch.tanh(self.predict(r) / FA.STEP_M)
            p = FA.clamp_pose(FA.apply_pose(p, d))
            r = self.residual(Fm, p)
        return p, d, E0, self.energy(r)


class GraphRunner:
    """CUDA-graph a function of static-shape tensors; call(*inputs) copies inputs and replays."""
    def __init__(self, fn, *examples, warmup=3):
        self.fn = fn
        self.inp = [e.clone() for e in examples]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(warmup):
                fn(*self.inp)
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g), torch.no_grad():
            self.out = fn(*self.inp)

    def __call__(self, *inputs):
        for b, x in zip(self.inp, inputs):
            b.copy_(x)
        self.g.replay()
        return self.out


def _region(A, yi0, yi1, xi0, xi1):
    """A[ys][:, xs] with clipped (edge-replicated) indices, without copying full rows (bit-identical)."""
    H, W = A.shape[:2]
    if yi0 >= 0 and xi0 >= 0 and yi1 <= H and xi1 <= W:
        return np.ascontiguousarray(A[yi0:yi1, xi0:xi1])
    return A[np.ix_(np.clip(np.arange(yi0, yi1), 0, H - 1), np.clip(np.arange(xi0, xi1), 0, W - 1))]


def context_crop(A, ob, S=160, TARGET=float(np.sqrt(48 * 51))):
    """= tmpl30_common.context_crop (identical output), faster region extraction."""
    from PIL import Image
    y0b, x0b, y1b, x1b = [float(v) for v in ob]
    cx, cy = (x0b + x1b) / 2, (y0b + y1b) / 2
    w, h = max(x1b - x0b, 1.0), max(y1b - y0b, 1.0)
    f = TARGET / np.sqrt(w * h); side = S / f
    x0, y0 = cx - side / 2, cy - side / 2
    xi0, yi0 = int(np.floor(x0)) - 2, int(np.floor(y0)) - 2
    xi1, yi1 = int(np.ceil(x0 + side)) + 2, int(np.ceil(y0 + side)) + 2
    region = Image.fromarray(_region(A, yi0, yi1, xi0, xi1))
    method = Image.LANCZOS if f < 1 else Image.BICUBIC
    crop = region.resize((S, S), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + side, y0 - yi0 + side))
    return np.asarray(crop), np.array([S / 2, S / 2, w * f, h * f], np.float32), float(f), (x0, y0)


def patch(A, ob, SIZE=64, MARGIN=1.25):
    """= tmpl30_patches.patch (identical output), faster region extraction."""
    from PIL import Image
    cy, cx = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
    h, w = max(ob[2] - ob[0], 1.0) * MARGIN, max(ob[3] - ob[1], 1.0) * MARGIN
    y0, x0 = cy - h / 2, cx - w / 2
    yi0, xi0 = int(np.floor(y0)) - 2, int(np.floor(x0)) - 2; yi1, xi1 = int(np.ceil(y0 + h)) + 2, int(np.ceil(x0 + w)) + 2
    reg = Image.fromarray(_region(A, yi0, yi1, xi0, xi1))
    method = Image.LANCZOS if max(h, w) > SIZE else Image.BICUBIC
    return np.asarray(reg.resize((SIZE, SIZE), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + w, y0 - yi0 + h)))


def fold_bn(model):
    """Fold BatchNorm into the preceding convolution of every Ultralytics Conv block (as DetectionModel.fuse())."""
    from ultralytics.utils.torch_utils import fuse_conv_and_bn
    for m in model.modules():
        if hasattr(m, "bn") and hasattr(m, "forward_fuse") and isinstance(m.bn, torch.nn.BatchNorm2d):
            m.conv = fuse_conv_and_bn(m.conv, m.bn); delattr(m, "bn"); m.forward = m.forward_fuse
    return model
