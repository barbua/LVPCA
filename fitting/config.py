"""Shared configuration for the speed-limit-40 PCA pipeline."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os

DATA_ROOT = RP.DATA
MTSD_DIR = os.path.join(DATA_ROOT, "MTSD")
ANNOT_ZIP = os.path.join(MTSD_DIR, "fully_annotated_annotation.zip")
TRAIN_IMAGE_ZIPS = [os.path.join(MTSD_DIR, f"fully_annotated_images.train.{k}.zip") for k in range(3)]
VAL_IMAGE_ZIP = os.path.join(MTSD_DIR, "fully_annotated_images.val.zip")
VAL_IMAGE_DIR = os.path.join(MTSD_DIR, "images-val")   # extracted val images (used if present)

ANNOT_PREFIX = "mtsd_v2_fully_annotated/annotations/"
SPLIT_PREFIX = "mtsd_v2_fully_annotated/splits/"

LABEL = "regulatory--maximum-speed-limit-40--g1"
# Instances with any of these properties set are excluded.
EXCLUDE_FLAGS = ("occluded", "out-of-frame", "dummy")
KEEP_PROPS = ("occluded", "out-of-frame", "ambiguous", "dummy", "exterior", "included")

# Dataset switch: LVPCA_DATASET=sign40 (default; speed-limit-40 only, outputs/) or speed (all numeric
# regulatory--maximum-speed-limit-*--g1 classes, class-balanced training pool; outputs/speed/).
DATASET = os.environ.get("LVPCA_DATASET", "sign40")
_OUT_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT_DIR = _OUT_BASE if DATASET == "sign40" else os.path.join(_OUT_BASE, DATASET)
TRAIN_BOXES = "sign40_train_boxes.csv" if DATASET == "sign40" else "train_boxes.csv"
# Sign shape inside its box (mask for pixel and feature appearance models): circular signs -> inscribed ellipse;
# yield sign -> inverted triangle (top-left, top-right corners, bottom center).
SHAPE = "triangle_down" if DATASET == "yield" else "ellipse"
# LS targets for nested shapes: fit them with a margin-band model (triangle enlarged by 1 + LS_MARGIN); 0 = plain mask.
LS_MARGIN = 0.75 if DATASET == "yield" else 0.0
N_THREADS = 16
