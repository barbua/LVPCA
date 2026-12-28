"""Collect LABEL boxes from the MTSD train/val splits and resample each crop to the
median training box size (w x h). Writes boxes CSVs and uint8 crop arrays to OUT_DIR.

Outputs
  sign40_train_boxes.csv / sign40_val_boxes.csv  - retained boxes (image id, box, flags)
  crops.npy / crops_val.npy                      - (N, H, W, 3) uint8 patches
  patch_size.json                                - median box size and canonical patch size
"""
import io, json, os, zipfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import config as C


def read_split(za, name):
    return za.read(C.SPLIT_PREFIX + name + ".txt").decode().split()


def collect_boxes(za, image_ids):
    rows = []
    for img in image_ids:
        a = json.loads(za.read(C.ANNOT_PREFIX + img + ".json"))
        for o in a["objects"]:
            if o["label"] != C.LABEL:
                continue
            b, p = o["bbox"], o["properties"]
            rows.append(dict(img=img, W=a["width"], H=a["height"], pano=a["ispano"],
                             x0=b["xmin"], y0=b["ymin"], x1=b["xmax"], y1=b["ymax"],
                             **{k: p[k] for k in C.KEEP_PROPS}))
    df = pd.DataFrame(rows)
    df["w"] = df.x1 - df.x0
    df["h"] = df.y1 - df.y0
    return df


def drop_flagged(df):
    bad = np.zeros(len(df), bool)
    for f in C.EXCLUDE_FLAGS:
        bad |= df[f].astype(bool).values
    return df[~bad].reset_index(drop=True)


def crop_resize(im, r, mw, mh):
    """Tight box crop -> (mw, mh). Lanczos when shrinking, bicubic when enlarging."""
    method = Image.BICUBIC if r.w < mw else Image.LANCZOS
    return np.asarray(im.crop((r.x0, r.y0, r.x1, r.y1)).resize((mw, mh), method))


def image_locator(zips):
    loc = {}
    for zp in zips:
        for n in zipfile.ZipFile(zp).namelist():
            if n.endswith(".jpg"):
                loc[os.path.basename(n)[:-4]] = zp
    return loc


def extract(df, mw, mh, loc=None, folder=None):
    groups = df.groupby("img").groups

    def load(img):
        if folder is not None and os.path.exists(os.path.join(folder, img + ".jpg")):
            return Image.open(os.path.join(folder, img + ".jpg")).convert("RGB")
        with zipfile.ZipFile(loc[img]) as z:
            return Image.open(io.BytesIO(z.read("images/" + img + ".jpg"))).convert("RGB")

    def work(img):
        im = load(img)
        return [(i, crop_resize(im, df.loc[i], mw, mh)) for i in groups[img]]

    X = np.zeros((len(df), mh, mw, 3), np.uint8)
    with ThreadPoolExecutor(C.N_THREADS) as ex:
        for out in ex.map(work, list(groups)):
            for i, a in out:
                X[i] = a
    return X


def main():
    os.makedirs(C.OUT_DIR, exist_ok=True)
    t = time.time()
    za = zipfile.ZipFile(C.ANNOT_ZIP)
    train_all = collect_boxes(za, read_split(za, "train"))
    train = drop_flagged(train_all)
    mw, mh = int(round(train.w.median())), int(round(train.h.median()))
    print(f"train: {len(train_all)} instances in {train_all.img.nunique()} images; "
          f"{len(train)} after dropping {C.EXCLUDE_FLAGS}")
    print(f"median box {train.w.median():.3f} x {train.h.median():.3f} px -> patch {mw} x {mh}")
    val = drop_flagged(collect_boxes(za, read_split(za, "val")))
    print(f"val: {len(val)} retained instances")

    Xtr = extract(train, mw, mh, loc=image_locator(C.TRAIN_IMAGE_ZIPS))
    vfolder = C.VAL_IMAGE_DIR if os.path.isdir(C.VAL_IMAGE_DIR) else None
    Xva = extract(val, mw, mh, loc=None if vfolder else image_locator([C.VAL_IMAGE_ZIP]), folder=vfolder)

    train.to_csv(os.path.join(C.OUT_DIR, "sign40_train_boxes.csv"), index=False)
    val.to_csv(os.path.join(C.OUT_DIR, "sign40_val_boxes.csv"), index=False)
    np.save(os.path.join(C.OUT_DIR, "crops.npy"), Xtr)
    np.save(os.path.join(C.OUT_DIR, "crops_val.npy"), Xva)
    json.dump(dict(label=C.LABEL, n_train_all=len(train_all), n_train_images=int(train_all.img.nunique()),
                   n_train=len(train), n_val=len(val),
                   flag_counts={f: int(train_all[f].sum()) for f in C.EXCLUDE_FLAGS},
                   median_w=float(train.w.median()), median_h=float(train.h.median()),
                   patch_w=mw, patch_h=mh),
              open(os.path.join(C.OUT_DIR, "patch_size.json"), "w"), indent=2)
    print(f"crops {Xtr.shape}, val {Xva.shape}  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
