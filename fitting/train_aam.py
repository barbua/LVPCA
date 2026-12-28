"""Train AAM-style recurrent fitters for the speed-limit-40 sign.

Dynamics (all methods):  h_{t+1} = clamp(h_t (+) m tanh(R_theta(r(h_t)) / m)),  r = aam.reg_input(I, h)
Methods
  classic  Cootes et al. 1998: ridge regression of the correction on residuals from
           single-step perturbations; fitting uses the paper's step-size search.
  bptt     unroll T steps from perturbed starts, back-propagate through time.
  rbp      Neumann-RBP (Liao et al. 2018): iterate to a fixed point without graph, then
           K vector-Jacobian products at h* for the implicit gradient.
  crbp     RBP + Lipschitz-coefficient penalty ||(1^T J - lambda)_+||^2 at h*
           (Linsley et al. 2020), with J the Jacobian of the dimensionless map z -> correction.
Regressors: linear (A r + b0) or a small CNN on the masked residual image.
Loss: weighted squared state error to the target (LS optimum from the annotation by default)
      + fixed-point term ||R(r(h_target))||^2 (zero predicted correction at the solution).
Model selection on the inner validation split only (mean IoU after T_SEL steps).

    python train_aam.py --method bptt --reg cnn --seed 0
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from aam_model import AAM, OUT, load_split, perturb_pose, box_iou, residual_jacobian, image_gradients

import splits
RUNS = splits.runs_dir("aam_runs")          # outputs/aam_runs, or outputs/splits/k{k}/aam_runs
PERT = {"small": (0.10, 0.10, 0.05), "train": (0.30, 0.25, 0.10)}   # (t_max, s_max, asp_max)
T_SEL = 10
N_VAL_STARTS = 4


# ---------------------------------------------------------------- regressors
class LinearReg(nn.Module):
    def __init__(self, aam, out=None):
        super().__init__()
        self.lin = nn.Linear(3 * aam.P, out or aam.D)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)

    def forward(self, r, aam):
        return self.lin(r.reshape(len(r), -1))


class CNNReg(nn.Module):
    def __init__(self, aam, width=32, out=None):
        super().__init__()
        w = width; act = nn.GELU
        self.net = nn.Sequential(nn.Conv2d(3, w, 3, padding=1), act(),
                                 nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), act(),
                                 nn.Conv2d(2 * w, 2 * w, 3, stride=2, padding=1), act(),
                                 nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1), act())
        with torch.no_grad():
            n = self.net(torch.zeros(1, 3, aam.H, aam.W)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n, 256), act(), nn.Linear(256, out or aam.D))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, r, aam):
        return self.head(self.net(aam.to_image(r)))


def make_reg(kind, aam, project=False):
    """project=True: the regressor predicts pose corrections only (4 outputs); appearance is
    estimated by PCA projection and gain/offset in closed form at every iteration."""
    reg = (LinearReg if kind == "linear" else CNNReg)(aam, out=4 if project else None).to(aam.mu.device)
    reg.project = project
    return reg


def is_proj(reg):
    return getattr(reg, "project", False)


def reg_in(aam, reg, I, h):
    return aam.proj_residual(I, h[:, :4]) if is_proj(reg) else aam.reg_input(I, h)


def predict(aam, reg, I, h):
    """Full D-dim correction (latent entries are zero in projected mode)."""
    d = reg(reg_in(aam, reg, I, h), aam)
    return torch.cat([d, d.new_zeros(len(d), aam.D - 4)], 1) if is_proj(reg) else d


def advance(aam, reg, I, h, d):
    h = aam.clamp(aam.apply(h, d))
    return aam.complete(I, h[:, :4]) if is_proj(reg) else h


# ---------------------------------------------------------------- dynamics helpers
def step_limit(aam):
    """Per-dimension trust region m for the soft step limit d <- m tanh(d / m)."""
    m = torch.ones(aam.D, device=aam.mu.device)
    m[:4] = 0.5; m[10:] = 2.0
    return m


def step(aam, reg, I, h):
    """One step of the dynamics. The soft limit is the identity for small corrections,
    so fixed points (d = 0) are unchanged. In projected mode the latents are re-estimated
    from the new pose (PCA projection + closed-form gain/offset)."""
    d = predict(aam, reg, I, h)
    m = step_limit(aam)
    d = m * torch.tanh(d / m)
    return advance(aam, reg, I, h, d), d


def state_weights(aam):
    w = torch.ones(aam.D, device=aam.mu.device)
    w[4:10] = 0.3; w[10:] = 0.1
    return w


def state_loss(aam, h, h_tgt, W):
    return ((aam.error(h, h_tgt) ** 2) * W).sum(1).mean()


def starts(aam, I, h_tgt, gen, pert="train", latent_pert=False):
    pose = perturb_pose(h_tgt[:, :4], gen, *PERT[pert])
    h0 = aam.init_state(I, pose)
    if latent_pert:   # classic-AAM style: also displace the latents around the target
        B = len(h0); dev = h0.device
        u = lambda lo, hi, n: lo + (hi - lo) * torch.rand(B, n, generator=gen, device=dev)
        h0 = torch.cat([pose, h_tgt[:, 4:7] + u(-0.2, 0.2, 3), h_tgt[:, 7:10] + h_tgt[:, 4:7].exp() * u(-0.3, 0.3, 3),
                        h_tgt[:, 10:] + 0.5 * aam.sigma * torch.randn(B, aam.k, generator=gen, device=dev)], 1)
    return h0


@torch.no_grad()
def run(aam, reg, I, h0, T, record=False):
    h = h0; hs = [h0] if record else None; ds = []
    for _ in range(T):
        h, d = step(aam, reg, I, h)
        if record:
            hs.append(h); ds.append(d)
    return (h, hs, ds) if record else h


def batched(fn, n, bs=512):
    out = [fn(slice(i, min(i + bs, n))) for i in range(0, n, bs)]
    return torch.cat(out) if torch.is_tensor(out[0]) else out


def val_metric_long(aam, reg, Iv, hv, h0v, T_short=T_SEL, T_long=100):
    """Mean IoU at T_short and T_long from one 100-step run (dynamics only)."""
    with torch.no_grad():
        idx = torch.arange(len(h0v), device=h0v.device) % len(Iv)
        h = h0v; out = {}
        for t in range(1, T_long + 1):
            h, _ = step(aam, reg, Iv[idx], h)
            if t in (T_short, T_long):
                iou = box_iou(h[:, :4], hv[idx, :4]); out[t] = (float(iou.mean()), float((iou >= 0.8).float().mean()))
    return out


def val_metric(aam, fitter, Iv, hv, h0v, T=T_SEL):
    with torch.no_grad():
        idx = torch.arange(len(h0v), device=h0v.device) % len(Iv)
        h = fitter(Iv[idx], h0v, T)
        iou = box_iou(h[:, :4], hv[idx, :4])
    return float(iou.mean()), float((iou >= 0.8).float().mean())


def val_starts(aam, Iv, hv, seed=1234):
    g = torch.Generator(device=Iv.device).manual_seed(seed)
    idx = torch.arange(N_VAL_STARTS * len(Iv), device=Iv.device) % len(Iv)
    return starts(aam, Iv[idx], hv[idx], g)


# ---------------------------------------------------------------- classic AAM
def nsample_energy(aam, I, h, prior=1.0):
    r, _ = residual_jacobian(aam, image_gradients(I), h, prior, "nsample")
    return (r ** 2).mean(1)


@torch.no_grad()
def classic_fit(aam, reg, I, h0, T, steps=(1.0, 1.5, 0.5, 0.25), record=False):
    """AAM search: d = A r; accept the first step size in `steps` that lowers the
    sample-normalized LS energy; otherwise keep the state (converged for that sample)."""
    h = h0; E = nsample_energy(aam, I, h); hs = [h0]
    for _ in range(T):
        d = predict(aam, reg, I, h); done = torch.zeros(len(h), dtype=torch.bool, device=h.device); hn = h.clone()
        for k in steps:
            hk = advance(aam, reg, I, h, k * d); Ek = nsample_energy(aam, I, hk)
            acc = (Ek < E) & ~done
            hn[acc] = hk[acc]; E = torch.where(acc, Ek, E); done |= acc
        h = hn
        if record:
            hs.append(h)
    return (h, hs) if record else h


def train_classic(aam, I, h_tgt, Iv, hv, seed, n_per=20, project=False, log=print):
    g = torch.Generator(device=I.device).manual_seed(seed)
    h0v = val_starts(aam, Iv, hv)
    best = None
    for pert in ["small", "train"]:
        X, Y = [], []
        for _ in range(n_per):
            if project:
                h0 = aam.complete(I, perturb_pose(h_tgt[:, :4], g, *PERT[pert]))
                X.append(aam.proj_residual(I, h0[:, :4]).reshape(len(I), -1)); Y.append(aam.correction(h0, h_tgt)[:, :4])
                continue
            h0 = starts(aam, I, h_tgt, g, pert, latent_pert=True)
            X.append(aam.reg_input(I, h0).reshape(len(I), -1)); Y.append(aam.correction(h0, h_tgt))
        X, Y = torch.cat(X), torch.cat(Y)
        xm, ym = X.mean(0), Y.mean(0); Xc, Yc = X - xm, Y - ym
        G = Xc.T @ Xc; XtY = Xc.T @ Yc; tr = torch.trace(G) / G.shape[0]
        for lam in [1e-3, 1e-2, 1e-1, 1.0]:
            A = torch.linalg.solve(G + lam * tr * torch.eye(G.shape[0], device=G.device), XtY)   # (3P, D)
            reg = make_reg("linear", aam, project)
            with torch.no_grad():
                reg.lin.weight.copy_(A.T); reg.lin.bias.copy_(ym - xm @ A)
            iou, succ = val_metric(aam, lambda Ii, hh, T: classic_fit(aam, reg, Ii, hh, T), Iv, hv, h0v, T=20)
            log(f"classic pert={pert} lam={lam:g}: val IoU {iou:.3f} succ {succ:.3f}")
            if best is None or iou > best[0]:
                best = (iou, succ, pert, lam, {k: v.detach().clone() for k, v in reg.state_dict().items()})
    return best


# ---------------------------------------------------------------- RBP pieces
def zdim(aam, reg):
    return 4 if is_proj(reg) else aam.D


def phi(aam, reg, I, h_star, z):
    """Dimensionless one-step map around h*: z -> correction(h*, F(h* (+) z)).
    In projected mode z and the output cover the pose only (latents are functions of the pose)."""
    if is_proj(reg):
        h = aam.complete(I, aam.apply(h_star, torch.cat([z, z.new_zeros(len(z), aam.D - 4)], 1))[:, :4])
        hn, _ = step(aam, reg, I, h)
        return aam.correction(h_star, hn)[:, :4]
    h = aam.apply(h_star, z)
    hn, _ = step(aam, reg, I, h)
    return aam.correction(h_star, hn)


def forward_to_fixed_point(aam, reg, I, h0, max_steps=50, tol=1e-4):
    with torch.no_grad():
        h = h0
        for t in range(max_steps):
            h, d = step(aam, reg, I, h)
            if d.abs().max() < tol:
                break
    return h, t + 1


def lcp_penalty(aam, reg, I, h_star, lam):
    z = h_star.new_zeros(len(h_star), zdim(aam, reg), requires_grad=True)
    out = phi(aam, reg, I, h_star.detach(), z)
    u = torch.autograd.grad(out, z, torch.ones_like(out), create_graph=True)[0]     # 1^T J per sample
    return ((u - lam).clamp_min(0) ** 2).sum(1).mean()


def neumann_rbp_backward(aam, reg, I, h_star, loss_fn, K, guard=10.0, stats=None):
    """Accumulate parameter gradients of loss_fn(h*) via K-step Neumann-RBP in z-coordinates.
    Divergence guard (deviation from Liao et al.): stop adding terms once ||v_k|| > guard*||g||,
    i.e. when the series is visibly not converging because F is not contractive at h*."""
    h_star = h_star.detach()
    z = h_star.new_zeros(len(h_star), zdim(aam, reg), requires_grad=True)
    zf = torch.cat([z, z.new_zeros(len(z), aam.D - z.shape[1])], 1) if z.shape[1] < aam.D else z
    L = loss_fn(aam.apply(h_star, zf))
    g = torch.autograd.grad(L, z)[0]
    z2 = h_star.new_zeros(len(h_star), zdim(aam, reg), requires_grad=True)
    out = phi(aam, reg, I, h_star, z2)
    v, s = g, g.clone(); gn = g.norm(); used = K
    for k in range(K):
        v = torch.autograd.grad(out, z2, v, retain_graph=True)[0]
        if not torch.isfinite(v).all() or v.norm() > guard * gn:
            used = k; break
        s = s + v
    if stats is not None:
        stats["terms"] = used
    params = [p for p in reg.parameters() if p.requires_grad]
    grads = torch.autograd.grad(out, params, s, allow_unused=True)
    for p, gp in zip(params, grads):
        if gp is not None:
            p.grad = gp if p.grad is None else p.grad + gp
    return L.detach()


# ---------------------------------------------------------------- gradient-based training
def train_gradient(aam, method, kind, I, h_tgt, Iv, hv, seed, steps=4000, bs=64, T=10, K=20,
                   lam_fp=1.0, lam_lcp=10.0, lcp_lambda=0.9, lr=None, init=None, project=False, clip=10.0, log=print):
    torch.manual_seed(seed)
    reg = make_reg(kind, aam, project)
    if init is not None:            # e.g. the classic-AAM ridge solution for the linear regressor
        reg.load_state_dict(init)
    lr = lr or (1e-6 if kind == "linear" else (3e-4 if project else 1e-3))
    opt = torch.optim.Adam(reg.parameters(), lr=lr)
    warm = 200 if project and kind == "cnn" else 0      # projected CNN diverged at 1e-3 without warmup
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm if warm else 1.0)
                                              * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    g = torch.Generator(device=I.device).manual_seed(seed)
    W = state_weights(aam); h0v = val_starts(aam, Iv, hv)
    if project:
        W = W.clone(); W[4:] = 0.0          # latents are not free: supervise the pose only
    fitter = lambda Ii, hh, TT: run(aam, reg, Ii, hh, TT)
    best, best100, hist = None, None, []
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    wt = torch.arange(1, T + 1, device=I.device, dtype=torch.float32); wt = wt / wt.sum()
    nstats = {"terms": K}; terms_log = []
    for it in range(1, steps + 1):
        idx = torch.randint(len(I), (bs,), generator=g, device=I.device)
        Ib, hb = I[idx], h_tgt[idx]
        h0 = starts(aam, Ib, hb, g)
        if project:
            h0 = aam.complete(Ib, h0[:, :4])
        opt.zero_grad(set_to_none=True)
        # fixed-point term: zero predicted correction at the target
        d_star = predict(aam, reg, Ib, aam.complete(Ib, hb[:, :4]) if project else hb)
        L_fp = lam_fp * ((d_star ** 2) * W).sum(1).mean()
        if method == "bptt":
            h = h0; L_state = 0.0
            for t in range(T):
                h, _ = step(aam, reg, Ib, h)
                L_state = L_state + wt[t] * state_loss(aam, h, hb, W)
            (L_state + L_fp).backward(); n_fwd = T
        else:
            h_star, n_fwd = forward_to_fixed_point(aam, reg, Ib, h0)
            L_state = neumann_rbp_backward(aam, reg, Ib, h_star, lambda hh: state_loss(aam, hh, hb, W), K, stats=nstats)
            extra = L_fp
            if method == "crbp":
                extra = extra + lam_lcp * lcp_penalty(aam, reg, Ib, h_star, lcp_lambda)
            extra.backward()
        torch.nn.utils.clip_grad_norm_(reg.parameters(), clip)
        opt.step(); sched.step()
        terms_log.append(nstats["terms"])
        if it % 250 == 0 or it == steps:
            vm = val_metric_long(aam, reg, Iv, hv, h0v)
            (iou, succ), (iou100, succ100) = vm[T_SEL], vm[100]
            hist.append(dict(val_iou100=iou100, val_succ100=succ100, neumann_terms=float(np.mean(terms_log[-250:])), it=it, loss=float(L_state.detach()) if torch.is_tensor(L_state) else float(L_state), fp=float(L_fp.detach()), val_iou=iou, val_succ=succ, n_fwd=n_fwd,
                             sec=time.time() - t0))
            log(f"{method}/{kind} s{seed} it {it}: state {float(L_state):.4f} fp {float(L_fp):.4f} "
                f"val IoU {iou:.3f} succ {succ:.3f} | @100 IoU {iou100:.3f} succ {succ100:.3f} | fwd {n_fwd} neumann {np.mean(terms_log[-250:]):.1f}")
            if best is None or iou > best[0]:
                best = (iou, succ, it, {k: v.detach().clone() for k, v in reg.state_dict().items()})
            if best100 is None or iou100 > best100[0]:
                best100 = (iou100, succ100, it, {k: v.detach().clone() for k, v in reg.state_dict().items()})
    mem = torch.cuda.max_memory_allocated() / 2 ** 20
    train_gradient.best100 = best100        # alternative selection (best val IoU at step 100)
    return best, hist, dict(peak_mem_mb=mem, sec=time.time() - t0, sec_per_step=(time.time() - t0) / steps)


def load_targets(target="ls", device="cuda"):
    T = torch.load(splits.path("aam_targets.pt"))
    return {sp: T[sp][target].to(device) for sp in T}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["classic", "bptt", "rbp", "crbp"], required=True)
    ap.add_argument("--reg", choices=["linear", "cnn"], default="linear")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--target", choices=["ls", "gt"], default="ls")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--lam_lcp", type=float, default=10.0)
    ap.add_argument("--init_from", choices=["none", "bptt"], default="none",
                    help="bptt: start from the same-seed BPTT checkpoint of this regressor/appearance mode (fine-tuning)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--clip", type=float, default=10.0)
    ap.add_argument("--appearance", choices=["predict", "project"], default="predict",
                    help="project: appearance by PCA projection, gain/offset closed form, regressor predicts pose only")
    a = ap.parse_args(argv)
    os.makedirs(RUNS, exist_ok=True)
    aam = AAM(k=20)
    I, _ = load_split("fit"); Iv, _ = load_split("val"); tg = load_targets(a.target)
    proj = a.appearance == "project"
    sfx = ('_proj' if proj else '') + ('_ftbptt' if a.init_from == 'bptt' else '')
    name = f"{a.method}_{a.reg if a.method != 'classic' else 'linear'}_{a.target}_s{a.seed}{sfx}{a.tag}"
    logf = open(os.path.join(RUNS, name + ".log"), "w")
    log = lambda m: (print(m, flush=True), logf.write(m + "\n"), logf.flush())
    if a.method == "classic":
        iou, succ, pert, lam, sd = train_classic(aam, I, tg["fit"], Iv, tg["val"], a.seed, project=proj, log=log)
        ck = dict(method="classic", reg="linear", target=a.target, seed=a.seed, state_dict=sd, project=proj,
                  val_iou=iou, val_succ=succ, pert=pert, ridge=lam)
    else:
        init = None
        if a.init_from == "bptt":
            init = torch.load(os.path.join(RUNS, f"bptt_{a.reg}_{a.target}_s{a.seed}{'_proj' if proj else ''}.pt"))["state_dict"]
        elif a.reg == "linear":        # linear arms start from the classic-AAM ridge solution (same seed)
            init = torch.load(os.path.join(RUNS, f"classic_linear_{a.target}_s{a.seed}{'_proj' if proj else ''}.pt"))["state_dict"]
        (iou, succ, it, sd), hist, cost = train_gradient(aam, a.method, a.reg, I, tg["fit"], Iv, tg["val"], a.seed,
                                                         steps=a.steps, T=a.T, K=a.K, init=init, lam_lcp=a.lam_lcp,
                                                         project=proj, lr=a.lr, clip=a.clip, log=log)
        ck = dict(method=a.method, reg=a.reg, target=a.target, seed=a.seed, state_dict=sd, project=proj, val_iou=iou,
                  val_succ=succ, best_it=it, history=hist, cost=cost, T=a.T, K=a.K, init_from=a.init_from,
                  state_dict_sel100=train_gradient.best100[3], val_iou100_sel100=train_gradient.best100[0],
                  best_it_sel100=train_gradient.best100[2])
    torch.save(ck, os.path.join(RUNS, name + ".pt"))
    log(f"saved {name}: val IoU {ck['val_iou']:.3f}")


if __name__ == "__main__":
    main()
