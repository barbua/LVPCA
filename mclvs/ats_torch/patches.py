"""Map attention-grid samples to patches of the high resolution image.

Port of ats/data/from_tensors.py (offset computation) and
ats/ops/extract_patches (zero-padded patch gather). Images are channels-first
(B, C, H, W) and samples/offsets are (row, col).
"""
import torch


def compute_patch_offsets(samples, sample_space, low_shape, high_shape,
                          patch_size, receptive_field=0):
    """Top-left corner, in high resolution pixels, of the patch for each sample.

    Pixel 0 of the sample space sits at steps/2 and the last pixel at
    space_available - steps/2; the patch is then centered on that position.

    Arguments
    ---------
        samples: (B, N, 2) int grid coordinates in the attention map
        sample_space: (h_att, w_att) shape of the attention map
        low_shape: (h, w) spatial shape of the low resolution view
        high_shape: (H, W) spatial shape of the high resolution image
        patch_size: (ph, pw)
        receptive_field: int, receptive field of the attention network; the
                         sample space covers low_shape - receptive_field and
                         samples are offset by receptive_field / 2

    Returns
    -------
        offsets: (B, N, 2) int64 top-left corners (may be negative / out of
                 bounds; `extract_patches` zero-pads)
    """
    device = samples.device
    f = lambda t: torch.as_tensor(t, dtype=torch.float32, device=device)
    sample_space = f(sample_space)
    low_shape = f(low_shape)
    high_shape = f(high_shape)
    patch_size = f(patch_size)

    scale_offsets = high_shape / low_shape
    previous_patch_size = low_shape - receptive_field
    space_available = previous_patch_size * scale_offsets
    steps = space_available / sample_space

    offsets_in = receptive_field / 2.0

    offsets = torch.round(
        offsets_in * scale_offsets
        + samples.to(torch.float32) * steps
        + steps / 2
        - patch_size / 2
    )
    return offsets.to(torch.int64)


def extract_patches(x, offsets, patch_size):
    """Extract (B, N) patches from (B, C, H, W) at the given top-left corners.

    Pixels outside the image are filled with zeros, matching the reference
    custom TensorFlow op. Differentiable w.r.t. `x`.
    """
    B, C, H, W = x.shape
    N = offsets.shape[1]
    ph, pw = int(patch_size[0]), int(patch_size[1])
    device = x.device

    r = offsets[..., 0:1] + torch.arange(ph, device=device)   # (B, N, ph)
    c = offsets[..., 1:2] + torch.arange(pw, device=device)   # (B, N, pw)

    valid_r = (r >= 0) & (r < H)
    valid_c = (c >= 0) & (c < W)
    rc = r.clamp(0, H - 1)
    cc = c.clamp(0, W - 1)

    idx = rc.unsqueeze(-1) * W + cc.unsqueeze(-2)             # (B, N, ph, pw)
    idx = idx.reshape(B, 1, N * ph * pw).expand(B, C, -1)

    patches = torch.gather(x.reshape(B, C, H * W), 2, idx)
    patches = patches.reshape(B, C, N, ph, pw).permute(0, 2, 1, 3, 4)

    mask = (valid_r.unsqueeze(-1) & valid_c.unsqueeze(-2)).unsqueeze(2)
    return patches * mask.to(patches.dtype)
