"""Context crops for AAM fitting.

For each retained sign, crop a square window of CONTEXT x the sign size around the box
center and resample it isotropically so the sign's geometric-mean size equals that of the
canonical 48x51 patch (~49.5 px). Out-of-image pixels are filled by edge replication.

Coordinates: continuous pixel coordinates, pixel (i, j) covers [j, j+1) x [i, i+1).
Ground-truth pose in crop coords: center (cx, cy) and box size (w, h).

Splits: train signs split by image into fit (90%) / val (10%) for model selection;
MTSD val split is the held-out test set (MTSD test has no public annotations).

Outputs: outputs/context_{fit,val,test}.npz with
  images (N,S,S,3) uint8, box (N,4) = [cx, cy, w, h] in crop coords, img (N,), scale (N,)
"""
import io, os, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import config as C
from extract_crops import image_locator

S = 160            # context crop size (px)
PATCH_W, PATCH_H = 48, 51
TARGET = float(np.sqrt(PATCH_W * PATCH_H))   # ~49.5 px: sign size in the crop
CONTEXT = S / TARGET                           # crop side / sign size (~3.2)
VAL_FRAC = 0.10
SEED = 0


def context_crop(im, r):
    """Returns (crop uint8 SxSx3, box [cx,cy,w,h] in crop coords, scale f)."""
    A = np.asarray(im)
    H, W = A.shape[:2]
    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    w, h = r.x1 - r.x0, r.y1 - r.y0
    f = TARGET / np.sqrt(w * h)       # isotropic scale: sign -> ~TARGET px
    side = S / f                         # window side in original pixels
    x0, y0 = cx - side / 2, cy - side / 2
    xi0, yi0 = int(np.floor(x0)) - 2, int(np.floor(y0)) - 2
    xi1, yi1 = int(np.ceil(x0 + side)) + 2, int(np.ceil(y0 + side)) + 2
    xs = np.clip(np.arange(xi0, xi1), 0, W - 1); ys = np.clip(np.arange(yi0, yi1), 0, H - 1)
    region = Image.fromarray(A[ys][:, xs])
    method = Image.LANCZOS if f < 1 else Image.BICUBIC
    crop = region.resize((S, S), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + side, y0 - yi0 + side))
    return np.asarray(crop), np.array([S / 2, S / 2, w * f, h * f]), f


def build(df, loc, folder=None):
    groups = df.groupby("img").groups
    out = {}

    def work(img):
        if folder and os.path.exists(os.path.join(folder, img + ".jpg")):
            im = Image.open(os.path.join(folder, img + ".jpg")).convert("RGB")
        else:
            with zipfile.ZipFile(loc[img]) as z:
                im = Image.open(io.BytesIO(z.read("images/" + img + ".jpg"))).convert("RGB")
        return [(i,) + context_crop(im, df.loc[i]) for i in groups[img]]

    with ThreadPoolExecutor(C.N_THREADS) as ex:
        for res in ex.map(work, list(groups)):
            for i, c, b, f in res:
                out[i] = (c, b, f)
    idx = sorted(out)
    return (np.stack([out[i][0] for i in idx]), np.stack([out[i][1] for i in idx]),
            np.array([out[i][2] for i in idx]), df.loc[idx, "img"].values)


def save(name, imgs, box, f, ids):
    np.savez_compressed(os.path.join(C.OUT_DIR, f"context_{name}.npz"), images=imgs, box=box, scale=f, img=ids)
    print(f"{name}: {len(imgs)} signs from {len(set(ids))} images")


def main():
    train = pd.read_csv(os.path.join(C.OUT_DIR, "sign40_train_boxes.csv"))
    test = pd.read_csv(os.path.join(C.OUT_DIR, "sign40_val_boxes.csv"))
    rng = np.random.default_rng(SEED)
    ims = np.array(sorted(train.img.unique())); rng.shuffle(ims)
    val_imgs = set(ims[: int(round(VAL_FRAC * len(ims)))])
    is_val = train.img.isin(val_imgs).values
    I, B, F, ids = build(train, image_locator(C.TRAIN_IMAGE_ZIPS))
    save("fit", I[~is_val], B[~is_val], F[~is_val], ids[~is_val])
    save("val", I[is_val], B[is_val], F[is_val], ids[is_val])
    folder = C.VAL_IMAGE_DIR if os.path.isdir(C.VAL_IMAGE_DIR) else None
    I, B, F, ids = build(test, None if folder else image_locator([C.VAL_IMAGE_ZIP]), folder)
    save("test", I, B, F, ids)


if __name__ == "__main__":
    main()
