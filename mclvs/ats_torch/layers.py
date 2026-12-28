"""Layers used by the attention-sampling models (port of ats/utils/layers.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .patches import extract_patches


class Conv2dSame(nn.Conv2d):
    """Conv2d with TensorFlow's "SAME" padding (asymmetric when needed)."""

    def forward(self, x):
        ih, iw = x.shape[-2:]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        dh, dw = self.dilation
        pad_h = max((-(-ih // sh) - 1) * sh + (kh - 1) * dh + 1 - ih, 0)
        pad_w = max((-(-iw // sw) - 1) * sw + (kw - 1) * dw + 1 - iw, 0)
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2,
                          pad_h // 2, pad_h - pad_h // 2])
        return self._conv_forward(x, self.weight, self.bias)


class SampleSoftmax(nn.Module):
    """Softmax over the whole sample (all positions), optionally smoothed
    towards the uniform distribution and with the channel dimension squeezed."""

    def __init__(self, squeeze_channels=False, smooth=0.0):
        super().__init__()
        self.squeeze_channels = squeeze_channels
        self.smooth = smooth

    def forward(self, x):
        s = x.shape
        y = torch.softmax(x.reshape(s[0], -1), dim=-1)
        if 0 < self.smooth < 1:
            y = y * (1 - self.smooth)
            y = y + self.smooth / y.shape[1]
        y = y.reshape(s)
        if self.squeeze_channels:
            y = y.squeeze(1)
        return y


class L2Normalize(nn.Module):
    """Normalize so that the features have unit L2 norm (section 3.2.1: this is
    what makes sampling from the attention distribution the minimum variance
    estimator)."""

    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, p=2, dim=self.dim)


def resize_images(x, size, mode="bilinear"):
    return F.interpolate(x, size=tuple(size), mode=mode, align_corners=False)


class ImageLinearTransform(nn.Module):
    """Random brightness/contrast adjustment a * I + b, applied to a fraction
    p of the images (train mode only)."""

    def __init__(self, a=(0.8, 1.2), b=(-0.1, 0.1), p=0.8):
        super().__init__()
        self._a, self._b, self._p = a, b, p

    def forward(self, x):
        if not self.training:
            return x
        s = (x.shape[0], 1, 1, 1)
        a = torch.empty(s, device=x.device).uniform_(self._a[0], self._a[1])
        b = torch.empty(s, device=x.device).uniform_(self._b[0], self._b[1])
        m = (torch.rand(s, device=x.device) < self._p).to(x.dtype)
        a = m * a + 1 - m
        b = m * b
        return a * x + b


class ImagePan(nn.Module):
    """Randomly translate the image, filling the exposed border with zeros
    (nearest-neighbour, i.e. integer shifts), on a fraction p of the images."""

    def __init__(self, pixels=100, p=0.8, horizontally=True, vertically=False):
        super().__init__()
        self._pixels = pixels
        self._p = p
        self._horizontally = horizontally
        self._vertically = vertically

    def forward(self, x):
        if not self.training:
            self.last_shift = [(0, 0)] * x.shape[0]
            return x
        B, C, H, W = x.shape
        t = torch.randint(-self._pixels, self._pixels + 1, (B, 2)).tolist()
        apply = (torch.rand(B) < self._p).tolist()

        # out[y, x] = in[y - dy, x - dx], zeros outside. Done as per-sample
        # slice copies: a gather over the full high resolution image would cost
        # an int64 index per pixel.
        out = torch.zeros_like(x)
        self.last_shift = [(0, 0)] * B          # (dy, dx) applied to each sample
        for b in range(B):
            if not apply[b]:
                out[b] = x[b]
                continue
            dy = t[b][0] if self._vertically else 0
            dx = t[b][1] if self._horizontally else 0
            self.last_shift[b] = (dy, dx)
            dst_y0, src_y0 = max(0, dy), max(0, -dy)
            dst_x0, src_x0 = max(0, dx), max(0, -dx)
            h = H - abs(dy)
            w = W - abs(dx)
            out[b, :, dst_y0:dst_y0 + h, dst_x0:dst_x0 + w] = \
                x[b, :, src_y0:src_y0 + h, src_x0:src_x0 + w]
        return out
