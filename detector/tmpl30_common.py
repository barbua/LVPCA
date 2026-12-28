"""Shared helpers for the 30-class family templates (detector + self-aligning template study).

Families (by appearance and box shape):
  0 round  : regulatory ... g1 (13 numeric classes) and the LED-100 sign -> ellipse mask
  1 white  : regulatory ... g2 / g3 tall white rectangles                -> full-box mask
  2 yellow : complementary ... plates                                    -> full-box mask
Coordinates: MC boxes are [y0, x0, y1, x1] in the 960x1280 letterbox frame; LVPCA crops use [cx, cy, w, h].
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import io, os, json, zipfile, threading
import numpy as np
from PIL import Image

DATA = RP.DATA
MC = RP.MC
LVPCA = RP.FITTING                        # AAM / feature-fitter modules
MTSD = os.path.join(DATA, "MTSD")
VAL_DIR = os.path.join(MTSD, "images-val")
TRAIN_ZIPS = [os.path.join(MTSD, f"fully_annotated_images.train.{k}.zip") for k in range(3)]
H_LB, W_LB = 960, 1280
FRAME = os.environ.get("TMPL30_FRAME", "0") == "1"    # 1: crops are cut from the 960x1280 letterboxed frame, not the full-resolution image
GTDIR = "tmpl30_frame" if FRAME else "tmpl30"         # annotation-placed context crops
S = 160                                   # context crop side (px)
TARGET = float(np.sqrt(48 * 51))          # sign size in the crop (~49.5 px), as in LVPCA extract_context
FAMILIES = ["round", "white", "yellow"]
FEAT = os.environ.get("TMPL30_FEAT", "dinov3")              # dinov3 | yolo (feature front end of templates and readers)
ROOT = ("tmpl30" if FEAT == "dinov3" else f"tmpl30_{FEAT}") + os.environ.get("TMPL30_TAG", "")   # e.g. TMPL30_TAG=_jit -> tmpl30_jit/     # per-backbone output root; gt crops and proposals are shared
VER = os.environ.get("TMPL30_VER", "")                       # e.g. "_p2": outputs with the retrained proposal network
ROOT = ROOT + VER
PROPS = "props" + VER              # top-300 proposal dumps
JITDIR = "tmpl30" + VER                                       # placement-jittered crops (depend on the proposals)


def prop_run(split):
    """Run folder of the proposal network (trunk + heads) of partition `split` (history.json, selection.json)."""
    return os.path.join(RP.DETECTOR, os.environ.get("PROP_RUNS", "props_runs_coco"), f"sp{split}")

CLASSES = json.load(open(os.path.join(MC, "mtsd_allsl.json")))["meta"]["classes"]   # index 0 = EMPTY


def family_of(c):
    n = CLASSES[int(c)]
    if n.startswith("complementary"):
        return 2
    if n.endswith("--g2") or n.endswith("--g3"):
        return 1
    return 0                               # g1 regulatory incl. led-100


FAMILY = np.array([-1] + [family_of(c) for c in range(1, len(CLASSES))])


def image_sizes():
    ds = json.load(open(os.path.join(MC, "mtsd_allsl.json")))
    return {it["key"]: (H_LB, W_LB) if FRAME else (it["height"], it["width"]) for s in ("train", "val") for it in ds[s]}


def lb_to_orig(box, hw):
    """box (..., 4) [y0,x0,y1,x1] in the letterbox frame -> original image pixels."""
    H, W = hw
    sc = min(W_LB / W, H_LB / H); ox, oy = (W_LB - W * sc) / 2, (H_LB - H * sc) / 2
    b = np.asarray(box, np.float64).copy()
    b[..., [0, 2]] = (b[..., [0, 2]] - oy) / sc
    b[..., [1, 3]] = (b[..., [1, 3]] - ox) / sc
    return b


_loc, _lock = None, threading.Lock()


def load_image(key):
    """Original-resolution RGB image of an MTSD key (val: extracted folder if present; otherwise from the zips)."""
    global _loc
    if FRAME:                                 # the letterboxed JPEG frame that YOLOv8 and the proposals read
        for s_ in ("val", "train"):
            q = os.path.join(RP.IMAGES, s_, key + ".jpg")
            if os.path.exists(q):
                im = Image.open(q).convert("RGB"); assert im.size == (W_LB, H_LB), (key, im.size); return im
        raise FileNotFoundError(key)
    p = os.path.join(VAL_DIR, key + ".jpg")
    if os.path.exists(p):
        return Image.open(p).convert("RGB")
    with _lock:
        if _loc is None:
            _loc = {}
            for zp in TRAIN_ZIPS + [os.path.join(MTSD, "fully_annotated_images.val.zip")]:
                for n in zipfile.ZipFile(zp).namelist():
                    if n.endswith(".jpg"):
                        _loc[os.path.basename(n)[:-4]] = zp
    with zipfile.ZipFile(_loc[key]) as z:
        return Image.open(io.BytesIO(z.read("images/" + key + ".jpg"))).convert("RGB")


def context_crop(A, ob):
    """A: HxWx3 uint8 original image; ob: [y0,x0,y1,x1] original px. Same resampling as LVPCA extract_context:
    square window of S/f px around the box center, sign geometric-mean size -> TARGET px.
    Returns (crop SxSx3 uint8, box [cx,cy,w,h] in crop px, f, window origin (x0, y0) in original px)."""
    H, W = A.shape[:2]
    y0b, x0b, y1b, x1b = [float(v) for v in ob]
    cx, cy = (x0b + x1b) / 2, (y0b + y1b) / 2
    w, h = max(x1b - x0b, 1.0), max(y1b - y0b, 1.0)
    f = TARGET / np.sqrt(w * h); side = S / f
    x0, y0 = cx - side / 2, cy - side / 2
    xi0, yi0 = int(np.floor(x0)) - 2, int(np.floor(y0)) - 2
    xi1, yi1 = int(np.ceil(x0 + side)) + 2, int(np.ceil(y0 + side)) + 2
    xs = np.clip(np.arange(xi0, xi1), 0, W - 1); ys = np.clip(np.arange(yi0, yi1), 0, H - 1)
    region = Image.fromarray(A[ys][:, xs])
    method = Image.LANCZOS if f < 1 else Image.BICUBIC
    crop = region.resize((S, S), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + side, y0 - yi0 + side))
    return np.asarray(crop), np.array([S / 2, S / 2, w * f, h * f], np.float32), float(f), (x0, y0)


def crop_pose_to_orig(pose, f, origin):
    """pose (...,4) [cx,cy,log w,log h] in crop px -> [y0,x0,y1,x1] original px."""
    pose = np.asarray(pose, np.float64)
    cx = origin[0] + pose[..., 0] / f; cy = origin[1] + pose[..., 1] / f
    w = np.exp(pose[..., 2]) / f; h = np.exp(pose[..., 3]) / f
    return np.stack([cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2], -1)


def orig_to_lb(b, hw):
    H, W = hw
    sc = min(W_LB / W, H_LB / H); ox, oy = (W_LB - W * sc) / 2, (H_LB - H * sc) / 2
    b = np.asarray(b, np.float64).copy()
    b[..., [0, 2]] = b[..., [0, 2]] * sc + oy
    b[..., [1, 3]] = b[..., [1, 3]] * sc + ox
    return b
