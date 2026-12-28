"""Multiply-accumulates of the YOLOv8s trunk (layers 0-4) used as the template front end, counted from layer shapes
(one MAC per weight application of every Conv2d), for a 320x320 input (2x-upsampled 160-px crop) and for the
full 960x1280 letterboxed frame. CPU only. Prints the counts and the parameter count."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tmpl30_yolo import YoloFront

fe = YoloFront(0).cpu().float()
macs = []
def hook(m, i, o):
    k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
    macs.append(o.numel() * k)
hs = [m.register_forward_hook(hook) for m in fe.feature.trunk.modules() if isinstance(m, nn.Conv2d)]
out = {}
for name, shape in (("crop_320", (1, 3, 320, 320)), ("frame_960x1280", (1, 3, 960, 1280))):
    macs.clear()
    with torch.no_grad():
        y = fe.feature.trunk(torch.zeros(shape))
    out[name] = dict(gmac=sum(macs) / 1e9, out_shape=list(y.shape))
out["params_M"] = sum(p.numel() for p in fe.feature.trunk.parameters()) / 1e6
print(json.dumps(out, indent=1))
