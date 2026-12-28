import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP

import os, sys, json, torch
MC=RP.MC; os.chdir(MC); sys.path.insert(0,MC); os.environ.setdefault("YOLO_OFFLINE","1")
from pyramid_det import PyramidDet
K=len(json.load(open("mtsd_allsl.json"))["meta"]["classes"])
m=PyramidDet(K,n_patches=16,trunk="yolov8s",sparse_patch=192,trunk_weights="weights/yolo/yolov8s.pt")
from collections import OrderedDict
g=OrderedDict()
for n,p in m.named_parameters():
    top=".".join(n.split(".")[:2]) if n.startswith("feature") else n.split(".")[0]
    g[top]=g.get(top,0)+p.numel()
print(dict(g))
