"""Locations used by all scripts. Set the environment variable LVPCA_DATA to the folder that holds the data
(default: ./data in this repository). Expected content of that folder (see README, "Data and weights"):
  MTSD/                    the Mapillary Traffic Sign Dataset archives, as downloaded
  mtsd_allsl_1280/         letterboxed 960x1280 images, written by prepare_data.py
  dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth     (or set DINOV3_WEIGHTS)
Every script imports this module; it also makes the modules of fitting/ and mclvs/ importable from the other folders."""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("LVPCA_DATA", os.path.join(ROOT, "data")))
IMAGES = os.path.join(DATA, "mtsd_allsl_1280")
DINOV3 = os.environ.get("DINOV3_WEIGHTS", os.path.join(DATA, "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth"))
FITTING = os.path.join(ROOT, "fitting")
DETECTOR = os.path.join(ROOT, "detector")
MC = os.path.join(ROOT, "detection_data")                  # image lists, partitions, baseline results, YOLOv8 weights
MCLVS = os.path.join(ROOT, "mclvs")                         # modules reused from the MCLVS project
YOLOV8N = os.path.join(ROOT, "yolov8n_baseline")
for _p in (FITTING, MCLVS):
    if _p not in sys.path:
        sys.path.append(_p)
