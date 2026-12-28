"""Build YOLOv8s-trunk feature maps and appearance models for one dataset and split (LVPCA_FEAT=yolo).
Usage: LVPCA_DATASET=<sign40|speed|yield> python build_yolo_feats.py SPLIT   -> splits/k{k}/feat_maps_yolo.pt, feat_appearance_yolo.pt"""
import os, sys, time
k = int(sys.argv[1]); os.environ["LVPCA_SPLIT"] = str(k); os.environ["LVPCA_FEAT"] = os.environ.get("LVPCA_FEAT", "yolo")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, splits, feat_aam
t0 = time.time()
if not os.path.exists(splits.path(f"feat_maps{feat_aam.SFX}.pt")):
    out = feat_aam.build_feature_maps()
    ev = out["eigenvalues"]; print(f"feature maps: fit {tuple(out['fit'].shape)}, channel PCA var {float(ev[:feat_aam.NCH].sum() / ev.sum()):.3f}", flush=True)
if not os.path.exists(splits.path(f"feat_appearance{feat_aam.SFX}.pt")):
    feat_aam.build_appearance_models(with_ae=False)
print(f"done k{k} {time.time() - t0:.0f}s", flush=True)
