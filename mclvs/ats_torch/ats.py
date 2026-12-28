"""The attention sampling module (port of ats/core/ats_layer.py)."""
import torch
import torch.nn as nn

from .expectation import expected
from .patches import compute_patch_offsets, extract_patches
from .sampling import sample


def multinomial_entropy(attention, strength=1.0, eps=1e-6):
    """Entropy regularization term of eq. 21, as a quantity to be *added* to
    the loss: strength * sum(a log a) / B == -strength * H(a). A positive
    `strength` therefore increases the entropy of the attention distribution.
    """
    B = attention.shape[0]
    return strength * (attention * torch.log(attention + eps)).sum() / B


class AttentionSampling(nn.Module):
    """Process a high resolution image through N patches sampled from an
    attention distribution computed on a low resolution view.

    Arguments
    ---------
        attention: module mapping the low resolution view to a (B, h, w)
                   distribution
        feature: module mapping (B*N, C, ph, pw) patches to (B*N, D) features
        patch_size: (ph, pw) patch size in high resolution pixels
        n_patches: int, number of patches to sample
        replace: bool, sample with replacement
        receptive_field: int, receptive field of the attention network
        entropy_strength: float, weight of the entropy regularizer (eq. 21)
    """

    def __init__(self, attention, feature, patch_size, n_patches,
                 replace=False, receptive_field=0, entropy_strength=0.0,
                 entropy_eps=1e-6):
        super().__init__()
        self.attention = attention
        self.feature = feature
        self.patch_size = tuple(patch_size)
        self.n_patches = n_patches
        self.replace = replace
        self.receptive_field = receptive_field
        self.entropy_strength = entropy_strength
        self.entropy_eps = entropy_eps

    def forward(self, x_low, x_high):
        B = x_low.shape[0]
        ph, pw = self.patch_size

        # Attention distribution over the low resolution view
        att = self.attention(x_low)
        self.attention_regularization = multinomial_entropy(
            att, self.entropy_strength, self.entropy_eps
        ) if self.entropy_strength != 0 else att.new_zeros(())

        # Sample positions and map them to high resolution patches
        samples, sampled_att = sample(self.n_patches, att, replace=self.replace)
        offsets = compute_patch_offsets(
            samples,
            sample_space=att.shape[1:],
            low_shape=x_low.shape[-2:],
            high_shape=x_high.shape[-2:],
            patch_size=self.patch_size,
            receptive_field=self.receptive_field,
        )
        patches = extract_patches(x_high, offsets, self.patch_size)

        # Features of the sampled patches only
        C = patches.shape[2]
        feats = self.feature(patches.reshape(B * self.n_patches, C, ph, pw))
        feats = feats.reshape(B, self.n_patches, -1)

        # Monte Carlo estimate of the attention-weighted expectation
        out = expected(sampled_att, feats, replace=self.replace)

        return out, att, patches
