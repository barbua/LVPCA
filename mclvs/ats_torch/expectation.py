"""Monte Carlo estimators of the attention-weighted feature expectation and
their gradients.

Port of ats/core/expectation.py. Both estimators are implemented as custom
autograd functions because the gradient used for training is *not* the autograd
gradient of the forward expression: it is the Monte Carlo gradient estimator
derived in the paper (eq. 12 for sampling with replacement, appendix C /
eq. 44 for sampling without replacement), in which each sampled feature's
gradient is reweighted inversely to its sampling probability.
"""
import torch


def _exclusive_cumsum(x, dim=1):
    return torch.cumsum(x, dim) - x


def _expand_many(x, n_axes):
    """Append `n_axes` trailing singleton dimensions."""
    for _ in range(n_axes):
        x = x.unsqueeze(-1)
    return x


class _ExpectedWithReplacement(torch.autograd.Function):
    """E[f] ~= sum_i w_i f_i for i.i.d. samples (eq. 4), with the gradient of
    eq. 12: d/dtheta == (1/N) sum_q d[a_q f_q]/dtheta / a_q."""

    @staticmethod
    def forward(ctx, weights, attention, features):
        axes = features.dim() - 2
        wf = _expand_many(weights, axes)
        F = (wf * features).sum(dim=1)
        ctx.save_for_backward(weights, attention, features)
        ctx.axes = axes
        return F

    @staticmethod
    def backward(ctx, grad):
        weights, attention, features = ctx.saved_tensors
        axes = ctx.axes
        g = grad.unsqueeze(1)

        # Gradient w.r.t. the sampled attention, scaled by 1 / a_q
        ga = g * features
        ga = ga.sum(dim=list(range(2, ga.dim())))
        ga = ga * weights / attention

        # Gradient w.r.t. the features
        gf = _expand_many(weights, axes) * g

        return None, ga, gf


class _ExpectedWithoutReplacement(torch.autograd.Function):
    """Unbiased estimator for samples drawn sequentially without replacement
    (eqs. 14-17): the n-th sample contributes f_n weighted by the probability
    mass still available when it was drawn."""

    @staticmethod
    def forward(ctx, weights, attention, features):
        axes = features.dim() - 2
        wf = _expand_many(weights, axes)
        af = _expand_many(attention, axes)

        # Probability mass still available when each sample was drawn
        pm = 1 - _exclusive_cumsum(attention, 1)
        pmf = _expand_many(pm, axes)

        Fa = af * features
        Fpm = pmf * features
        Fa_cumsum = _exclusive_cumsum(Fa, 1)
        F_estimator = Fa_cumsum + Fpm

        F = (wf * F_estimator).sum(dim=1)

        ctx.save_for_backward(weights, attention, features, pm, F_estimator)
        ctx.axes = axes
        return F

    @staticmethod
    def backward(ctx, grad):
        weights, attention, features, pm, F_estimator = ctx.saved_tensors
        axes = ctx.axes
        N = attention.shape[1]
        dtype, device = features.dtype, features.device
        g = grad.unsqueeze(1)

        # Gradient w.r.t. the attention
        probs = attention / pm
        probsf = _expand_many(probs, axes)
        ga1 = F_estimator / probsf
        rng = torch.arange(N, dtype=dtype, device=device)
        ga2 = (_exclusive_cumsum(features, 1) -
               _expand_many(rng, axes).unsqueeze(0) * features)
        ga = g * (ga1 + ga2)
        ga = ga.sum(dim=list(range(2, ga.dim())))
        ga = ga * weights

        # Gradient w.r.t. the features
        rrng = torch.arange(N - 1, -1, -1, dtype=dtype, device=device)
        gf = _expand_many(rrng, axes).unsqueeze(0)
        gf = _expand_many(pm, axes) + gf * _expand_many(attention, axes)
        gf = _expand_many(weights, axes) * gf * g

        return None, ga, gf


def expected(attention, features, replace=False, weights=None):
    """Approximate E_{I~a}[f_I] from a sampled set.

    Arguments
    ---------
        attention: (B, N) attention values of the sampled positions
        features: (B, N, ...) features of the sampled positions
        replace: bool, whether the samples were drawn with replacement
        weights: (B, N) or None (defaults to 1/N)
    """
    if weights is None:
        weights = torch.ones_like(attention) / attention.shape[1]
    E = _ExpectedWithReplacement if replace else _ExpectedWithoutReplacement
    return E.apply(weights, attention, features)
