"""Margin-band LS targets for nested (self-similar) sign shapes such as the yield sign.

The appearance model used only for the target LS fit is sampled over an enlarged frame: the mask is the sign's
inverted triangle enlarged about its centroid by 1 + delta (sign plus a background band). A box shrunk onto the
sign's inner white triangle then sees sign pixels where the model expects background, which removes part of the
spurious small-scale minimum. The fitters themselves keep the plain triangle mask."""
import os
import numpy as np
import torch
import torch.nn.functional as Fnn
import splits
from photometric_pca import fit_basis


def margin_mask(delta, pw=48, ph=51):
    f = 1 + delta
    R = max(0.5, 0.5 * f, -1 / 6 + 2 * f / 3, 1 / 6 + f / 3) + 0.02         # half-extent of the patch grid (box units)
    Wm, Hm = int(round(pw * 2 * R)), int(round(ph * 2 * R))
    yy, xx = np.mgrid[0:Hm, 0:Wm]; u = ((xx + 0.5) / Wm - 0.5) * 2 * R; v = ((yy + 0.5) / Hm - 0.5) * 2 * R
    c = -1.0 / 6                                                          # triangle centroid (v); u-centroid 0
    uu, vv = u / f, (v - c) / f + c
    return (np.abs(uu) <= 0.5 * (0.5 - vv)) & (vv >= -0.5), 2 * R


def build_margin_model(I, box, delta, path):
    """Fit the margin-band photometric PCA on context crops I at annotated boxes box=[cx,cy,w,h]; save npz."""
    mask, sc = margin_mask(delta)
    yy, xx = np.nonzero(mask); Hm, Wm = mask.shape
    u = torch.tensor(((xx + 0.5) / Wm - 0.5) * sc, device=I.device, dtype=torch.float32)
    v = torch.tensor(((yy + 0.5) / Hm - 0.5) * sc, device=I.device, dtype=torch.float32)
    Y = []
    for i in range(0, len(I), 256):
        B = box[i:i + 256]; x = B[:, 0:1] + B[:, 2:3] * u[None]; y = B[:, 1:2] + B[:, 3:4] * v[None]; S = I.shape[-1]
        g = torch.stack([2 * x / S - 1, 2 * y / S - 1], -1)[:, None]
        Y.append(Fnn.grid_sample(I[i:i + 256], g, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0].double().cpu())
    mu, U, ev = fit_basis(torch.cat(Y).numpy())
    np.savez(path, mask=mask, mean=mu.astype(np.float32), components=U.transpose(2, 0, 1).astype(np.float32),
             eigenvalues=ev.astype(np.float32), uv_scale=np.float32(sc), delta=np.float32(delta))
    return path
