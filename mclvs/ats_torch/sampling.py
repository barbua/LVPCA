"""Sample positions from a multinomial attention distribution over a grid.

Port of ats/core/sampling.py. Sampling without replacement uses the Gumbel-top-k
trick (equivalent to sequentially sampling from the renormalized distribution,
i.e. eq. 13 of the paper); sampling with replacement draws i.i.d. indices.
"""
import torch


def _sample_without_replacement(logits, n_samples):
    """Gumbel-max trick: top-k of (logits + Gumbel noise) == k draws without
    replacement from softmax(logits)."""
    u = torch.rand_like(logits)
    z = -torch.log(-torch.log(u))
    return torch.topk(logits + z, k=n_samples, dim=-1)[1]


def _sample_with_replacement(logits, n_samples):
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, n_samples, replacement=True)


def _unravel_index(flat_idx, shape):
    """Unravel flat indices into coordinates for `shape` (C-order)."""
    coords = []
    idx = flat_idx
    for dim in reversed(shape):
        coords.append(idx % dim)
        idx = torch.div(idx, dim, rounding_mode="floor")
    return torch.stack(list(reversed(coords)), dim=-1)


def sample(n_samples, attention, replace=False, use_logits=False):
    """Sample `n_samples` positions per datapoint from `attention`.

    Arguments
    ---------
        n_samples: int, patches to draw per image
        attention: (B, *space) tensor, a normalized distribution per datapoint
                   (or logits if `use_logits`)
        replace: bool, sample with replacement
        use_logits: bool, treat `attention` as unnormalized logits

    Returns
    -------
        samples: (B, N, len(space)) int64 grid coordinates
        sampled_attention: (B, N) the attention values at those coordinates
                           (differentiable w.r.t. `attention`)
    """
    B = attention.shape[0]
    space = tuple(attention.shape[1:])
    flat_att = attention.reshape(B, -1)

    logits = flat_att if use_logits else torch.log(flat_att)
    fn = _sample_with_replacement if replace else _sample_without_replacement
    flat_samples = fn(logits, n_samples)                       # (B, N)

    samples = _unravel_index(flat_samples, space)               # (B, N, D)
    sampled_attention = torch.gather(flat_att, 1, flat_samples)  # (B, N)

    return samples, sampled_attention
