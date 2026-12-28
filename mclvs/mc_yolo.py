#!/usr/bin/env python
"""MC-YOLOv8s: the 5-scale Monte Carlo detector with YOLOv8s' own backbone instead of the DINOv3 trunk.

The point of the comparison is to separate the two ingredients of the detector. YOLOv8s spends roughly 7 of
its 11.1 M parameters on the PAN neck and the three Detect heads, which score every cell of a P3/P4/P5
pyramid. The MC detector replaces both with one stride-8 feature map, a scale latent over five window sizes,
and a single shared window head evaluated at N sampled windows. Swapping the trunk for YOLOv8s layers 0-4
keeps the backbone fixed and asks what the sampling head alone is worth:

    YOLOv8s          = YOLO backbone + YOLO neck/head        (11.1 M trained)
    MC-YOLOv8s       = YOLO backbone + MC sampling head      (this file)
    5-scale MC       = frozen DINOv3 trunk + MC sampling head (0.62 M trained)
    DINOv3-YOLOv8s   = frozen DINOv3 trunk + YOLO neck/head  (dinov3_yolo.py)

YoloTrunk is layers 0-4 of YOLOv8s (stem, two stride-2 Convs and the two C2f stages up to P3): stride 8,
128 channels at scale s, COCO-initialized. It exposes the interface PyramidATS needs of a trunk - pooled(x)
on [0,1] RGB returning a (B, C, H/8, W/8) bf16 map, a `trunk` submodule (save_ckpt skips `feature.trunk`
unless fine-tuning) and set_finetune() - so pyramid_det.py can use it with --trunk yolov8s / yolov8s_frozen.

Batch norm stays in inference mode in both variants: the trunk is called both on whole images and on 192-px
sparse patches, so letting the running statistics update would mix two very different input distributions.
The fine-tuned variant therefore trains the convolution weights on frozen COCO statistics.

Usage (checks): python mc_yolo.py [--weights weights/yolo/yolov8s.pt]
"""
import os, sys
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

COCO = os.path.join("weights", "yolo", "yolov8s.pt")
P3_LAYERS = 5            # layers 0..4 of yolov8s.yaml: Conv, Conv, C2f, Conv, C2f -> P3/8


class YoloTrunk(nn.Module):
    """YOLOv8s stem..P3 as a PyramidDet trunk (stride 8, 128 channels at scale s)."""

    def __init__(self, weights=COCO, frozen=True, n_layers=P3_LAYERS):
        super().__init__()
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics.nn.tasks import load_checkpoint
        net, _ = load_checkpoint(weights)
        layers = list(net.float().model)[:n_layers]
        assert all(getattr(m, "f", -1) == -1 for m in layers), "layers 0..P3 must be a plain chain"
        self.trunk = nn.Sequential(*layers)
        self.out_channels = layers[-1].cv2.conv.out_channels if hasattr(layers[-1], "cv2") else None
        if self.out_channels is None:                     # fall back to a probe
            with torch.no_grad():
                self.out_channels = self.trunk(torch.zeros(1, 3, 64, 64)).shape[1]
        self.head = nn.Identity()                         # PyramidATS deletes this after construction
        self.frozen = bool(frozen)
        self.set_finetune(not self.frozen)

    finetune = False

    def set_finetune(self, on=True, grad_checkpoint=False):
        """Train the backbone as well (default: frozen). Batch norm stays in inference mode either way."""
        self.finetune, self.grad_checkpoint = bool(on), bool(grad_checkpoint)
        for p in self.trunk.parameters():
            p.requires_grad_(self.finetune)
        self.trunk.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()                                 # frozen COCO batch-norm statistics
        return self

    def pooled(self, x):
        """(B, 3, H, W) in [0, 1] -> (B, C, H/8, W/8) bf16, as SmallDinoFeatures.pooled does."""
        grad = self.finetune and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            if grad and self.grad_checkpoint:
                from torch.utils.checkpoint import checkpoint
                z = x
                for m in self.trunk:
                    z = checkpoint(m, z, use_reentrant=False)
            else:
                z = self.trunk(x)
        return z.to(torch.bfloat16)


def trunk_report(model):
    """Per-component parameter table of an MC-YOLOv8s model, in the format of the paper's Table 2."""
    import collections
    pc = collections.Counter(); frozen = 0
    for n, p in model.named_parameters():
        (pc.__setitem__(n.split(".")[0], pc[n.split(".")[0]] + p.numel()) if p.requires_grad
         else None)
        if not p.requires_grad:
            frozen += p.numel()
    rows = [("YOLOv8s backbone, layers 0-4 (stem..P3)", "960x1280 image resized by f", f"{model.feat}-ch map, stride 8",
             sum(p.numel() for p in model.feature.parameters()), "yes" if model.feature.finetune else "no"),
            ("Objectness o_ij", f"3 dense levels, {model.feat * 3} ch", "logit per 8-px cell", pc["pos_head"], "yes"),
            ("Scale proposal q(k|i,j)", f"3x3-averaged {model.feat * 3} ch", "5 window sizes", pc["scale_mlp"], "yes"),
            ("Window head (8x8, dilated)", "8x8 window of the map", "128-d feature", pc["head"], "yes"),
            ("Classifier", "L2-normalized feature", f"{model.classifier.out_features} classes", pc["classifier"], "yes"),
            ("Box regressor", "feature", "4 offsets", pc["regressor"], "yes")]
    w = max(len(r[0]) for r in rows)
    out = [f"{'Component':<{w}}  {'Input':<28} {'Output':<22} {'Parameters':>11}  Trained",
           "-" * (w + 70)]
    for a, b, c, d, e in rows:
        out.append(f"{a:<{w}}  {b:<28} {c:<22} {d:>11,}  {e}")
    out.append("-" * (w + 70))
    out.append(f"{'Total trained':<{w}}  {'':<28} {'':<22} {sum(p.numel() for p in model.parameters() if p.requires_grad):>11,}")
    out.append(f"{'Total frozen':<{w}}  {'':<28} {'':<22} {frozen:>11,}")
    return "\n".join(out)


if __name__ == "__main__":
    import argparse
    from pyramid_det import PyramidDet
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=COCO)
    ap.add_argument("--classes", type=int, default=31)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # the heads autocast to bf16 on CUDA only
    for frozen in (True, False):
        kind = "yolov8s_frozen" if frozen else "yolov8s"
        m = PyramidDet(a.classes, trunk=kind, sparse_patch=192, trunk_weights=a.weights).to(dev).eval()
        x = torch.zeros(1, 3, 960, 1280, device=dev)
        with torch.no_grad():
            o, lq, hmaps = m.proposals(m.linear_transform(x))
        print(f"\n=== {kind} ===")
        print(f"objectness grid {tuple(o.shape)}  log q {tuple(lq.shape)}  trunk channels {m.feat}  stride {m.stride}")
        print(trunk_report(m))
