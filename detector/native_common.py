"""Native-resolution patch utilities (frame capped at 2.5x the 960x1280 letterbox frame).

capped_image(key): original RGB image, Lanczos-downscaled by f_cap = min(1, 2.5 sc) when the original exceeds the
2.5x frame (sc = letterbox scale); returns (A, f_cap) with original-pixel coordinates scaling by f_cap.
patch(A, ob, size, margin): same resampling as tmpl30_patches.patch (square-pixel window of margin x box, Lanczos when
shrinking, bicubic when enlarging, edges replicated).
gt_crop(A, ob, S, target): same as tmpl30_common.context_crop with free crop side S and sign size target.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, numpy as np
from PIL import Image
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R)
import tmpl30_common as C
HW = C.image_sizes()


def capped_image(key, cap=2.5):
    A = C.load_image(str(key)); H, W = HW[str(key)]
    sc = min(C.W_LB / W, C.H_LB / H); f = min(1.0, cap * sc)
    if f < 1.0:
        A = A.resize((int(round(W * f)), int(round(H * f))), Image.LANCZOS)
    return np.asarray(A), f


def patch(A, ob, size=128, margin=1.25):
    H, W = A.shape[:2]
    cy, cx = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
    h, w = max(ob[2] - ob[0], 1.0) * margin, max(ob[3] - ob[1], 1.0) * margin
    y0, x0 = cy - h / 2, cx - w / 2
    yi0, xi0 = int(np.floor(y0)) - 2, int(np.floor(x0)) - 2; yi1, xi1 = int(np.ceil(y0 + h)) + 2, int(np.ceil(x0 + w)) + 2
    ys = np.clip(np.arange(yi0, yi1), 0, H - 1); xs = np.clip(np.arange(xi0, xi1), 0, W - 1)
    reg = Image.fromarray(A[ys][:, xs])
    method = Image.LANCZOS if max(h, w) > size else Image.BICUBIC
    return np.asarray(reg.resize((size, size), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + w, y0 - yi0 + h)))


def gt_crop(A, ob, S=320, target=2 * float(np.sqrt(48 * 51))):
    H, W = A.shape[:2]
    y0b, x0b, y1b, x1b = [float(v) for v in ob]
    cx, cy = (x0b + x1b) / 2, (y0b + y1b) / 2
    w, h = max(x1b - x0b, 1.0), max(y1b - y0b, 1.0)
    f = target / np.sqrt(w * h); side = S / f
    x0, y0 = cx - side / 2, cy - side / 2
    xi0, yi0 = int(np.floor(x0)) - 2, int(np.floor(y0)) - 2
    xi1, yi1 = int(np.ceil(x0 + side)) + 2, int(np.ceil(y0 + side)) + 2
    xs = np.clip(np.arange(xi0, xi1), 0, W - 1); ys = np.clip(np.arange(yi0, yi1), 0, H - 1)
    region = Image.fromarray(A[ys][:, xs])
    method = Image.LANCZOS if f < 1 else Image.BICUBIC
    crop = region.resize((S, S), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + side, y0 - yi0 + side))
    return np.asarray(crop), np.array([S / 2, S / 2, w * f, h * f], np.float32), float(f)
