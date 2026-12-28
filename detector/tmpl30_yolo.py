"""Feature front ends for the self-aligning templates and readers.

make_front(split): returns a module mapping (B,3,S,S) crops in [0,1] to a feature map spanning the crop:
  TMPL30_FEAT=dinov3 (default): LVPCA feat_aam.FrontEnd (DINOv3 ConvNeXt-L stem + stage 0 on the 2x crop; 192 ch, 80x80)
  TMPL30_FEAT=yolo           : YoloFront(split) = the trunk of the split-k proposal network (PROP_RUNS; YOLOv8s layers 0-4,
                               batch norm frozen) after its input transform, on the 2x crop; 128 ch, 40x40.
Both are frozen. Feature pixel i spans crop pixels [i, i+1) * S / map size, as grid_sample(align_corners=False) assumes;
for YOLO the stride-2 convolutions shift this by a constant fraction of a pixel, which the templates absorb in training.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C


class YoloFront(nn.Module):
    def __init__(self, split, up=2, weights="own"):
        """weights = "own": the trunk of the split-k proposal network; "coco": the COCO-pretrained YOLOv8s layers 0-4 (same
        architecture and input transform, never trained on MTSD; reader ablation)."""
        super().__init__()
        cwd = os.getcwd(); os.chdir(C.MC); sys.path.insert(0, C.MC); os.environ.setdefault("YOLO_OFFLINE", "1")
        try:
            from pyramid_det import PyramidDet
            from pyramid_ats import load_ckpt
            run = C.prop_run(split)
            A = json.load(open(os.path.join(run, "history.json")))["args"]; sel = json.load(open(os.path.join(run, "selection.json")))
            K = len(json.load(open("mtsd_allsl.json"))["meta"]["classes"])
            m = PyramidDet(K, trunk=A["trunk"], sparse_patch=A["sparse_patch"], trunk_weights=A.get("trunk_weights"))
            load_ckpt(m, os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/"))), "cpu")
            if weights == "coco":
                from mc_yolo import YoloTrunk, COCO
                m.feature.trunk.load_state_dict(YoloTrunk(COCO).trunk.state_dict())
        finally:
            os.chdir(cwd)
        self.lt, self.feature, self.up = m.linear_transform, m.feature, up
        self.out_channels = m.feature.out_channels
        self.eval().requires_grad_(False); self.ft = 0

    def set_ft(self, n):
        """Fine-tune the last n trunk layers (batch norm stays in inference mode); n = 0: frozen."""
        self.ft = int(n); self.feature.finetune = self.ft > 0; self.feature.grad_checkpoint = False
        for mod in list(self.feature.trunk)[len(self.feature.trunk) - self.ft:] if self.ft else []:
            mod.requires_grad_(True)
        return self

    def train(self, mode=True):
        return super().train(False)                       # always inference mode (frozen batch norm)

    def forward(self, I):
        x = F.interpolate(I, scale_factor=self.up, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.set_grad_enabled(self.ft > 0 and torch.is_grad_enabled()):
            return self.feature.pooled(self.lt(x)).float()


def feat_name():
    return os.environ.get("TMPL30_FEAT", "dinov3")


def make_front(split, device="cuda"):
    if feat_name() == "yolo":
        return YoloFront(split).to(device)
    sys.path.insert(0, C.LVPCA)
    import feat_aam as FA
    return FA.FrontEnd().to(device)
