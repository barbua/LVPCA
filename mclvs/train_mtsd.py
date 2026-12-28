#!/usr/bin/env python
"""Attention sampling on a three-class speed-limit task built from MTSD.

Mirrors section 4.4 of "Processing Megapixel Images with Deep Attention-Sampling
Models": a 4-way classification (no speed limit, or a 30/40/50 km/h sign),
one label per image and no per-patch annotation, with the attention computed on
a 0.3x view and 100x100 patches taken from the full resolution image.
"""
import argparse
import json
import os
import time

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ats_torch import (AttentionSampling, Conv2dSame, ImageLinearTransform,
                       ImagePan, L2Normalize, SampleSoftmax, resize_images)



# --------------------------------------------------------------------- data
SIGN_CENTERS = {}   # key -> (row, col) of the largest clean sign, filled from datasets whose items carry "center"


class SpeedLimits:
    """Images are pre-letterboxed to TARGET_H x TARGET_W by fetch_mtsd.py."""

    def __init__(self, root, dataset_json, split):
        data = json.load(open(dataset_json))
        self.classes = data["meta"]["classes"]
        self.high_shape = tuple(data["meta"]["target_high_resolution"])
        # items may name their image folder ("dir"), e.g. the held-out split stored with the train images
        self._items = [it for it in data[split]
                       if os.path.exists(os.path.join(root, it.get("dir", split), it["key"] + ".jpg"))]
        self._root = os.path.join(root, split)
        self._base = root
        for it in self._items:
            if it.get("center") is not None:
                SIGN_CENTERS[it["key"]] = tuple(it["center"])

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        """Returns a HWC uint8 array and the label."""
        it = self._items[i]
        with Image.open(os.path.join(self._base, it.get("dir", os.path.basename(self._root)), it["key"] + ".jpg")) as img:
            x = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return x, it["label"]

    @property
    def class_frequencies(self):
        f = np.zeros(len(self.classes), dtype=np.float32)
        for it in self._items:
            f[it["label"]] += 1
        return f / len(self._items)


class ThreadedLoader:
    """Batch loader that decodes JPEGs in a thread pool.

    DataLoader's worker processes cannot return tensors in this sandbox (the
    shared-memory manager is not permitted to open its socket), so decoding is
    done with threads instead; PIL releases the GIL inside the JPEG decoder.
    """

    def __init__(self, dataset, batch_size, shuffle=False, workers=8,
                 prefetch=4, seed=0):
        self._ds = dataset
        self._bs = batch_size
        self._shuffle = shuffle
        self._prefetch = prefetch
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._rng = np.random.RandomState(seed)

    def __len__(self):
        return int(np.ceil(len(self._ds) / self._bs))

    def _batches(self):
        order = (self._rng.permutation(len(self._ds)) if self._shuffle
                 else np.arange(len(self._ds)))
        return [order[i:i + self._bs] for i in range(0, len(order), self._bs)]

    def __iter__(self):
        batches = self._batches()
        inflight = deque()

        def submit(idxs):
            return [self._pool.submit(self._ds.__getitem__, int(j)) for j in idxs]

        for b in batches[:self._prefetch]:
            inflight.append(submit(b))
        for i in range(len(batches)):
            futs = inflight.popleft()
            nxt = i + self._prefetch
            if nxt < len(batches):
                inflight.append(submit(batches[nxt]))
            items = [f.result() for f in futs]
            x = torch.from_numpy(np.stack([it[0] for it in items]))
            y = torch.tensor([it[1] for it in items], dtype=torch.long)
            x = x.permute(0, 3, 1, 2).contiguous()
            if torch.cuda.is_available():
                x = x.pin_memory()
            yield x, y


# ------------------------------------------------------------------- models
def keras_init(module):
    """Keras defaults: Glorot uniform kernels and zero biases. PyTorch's
    default for Conv2d/Linear is a much narrower Kaiming uniform, which leaves
    the attention logits almost constant."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return module


def attention_network():
    """Four 3x3 valid convolutions (8 -> 16 -> 32 -> 1 channels) followed by
    8x8 max pooling; receptive field 9."""
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3), nn.ReLU(),
        nn.Conv2d(8, 16, 3), nn.ReLU(),
        nn.Conv2d(16, 32, 3), nn.ReLU(),
        nn.Conv2d(32, 1, 3),
        nn.MaxPool2d(8),
        SampleSoftmax(squeeze_channels=True, smooth=1e-4),
    )
    return keras_init(net)


class ResNetBlock(nn.Module):
    """Pre-activation residual block."""

    def __init__(self, cin, cout, stride, short):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = Conv2dSame(cin, cout, 3, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = Conv2dSame(cout, cout, 3, stride=1, bias=False)
        self.short = (Conv2dSame(cin, cout, 1, stride=stride, bias=False)
                      if short else None)

    def forward(self, x):
        x = F.relu(self.bn1(x))
        s = self.short(x) if self.short is not None else x
        y = self.conv1(x)
        y = F.relu(self.bn2(y))
        y = self.conv2(y)
        return y + s


# Layer count as in the paper: stem conv + 2 convs per residual block + the
# final linear classifier. ResNet-8 = 1 + 3*2 + 1, ResNet-4 = 1 + 1*2 + 1.
FEATURE_CONFIGS = {
    8: ((1, 2, 2, 2), (32, 32, 32, 32)),
    4: ((1, 2), (32, 32)),
}


class FeatureNetwork(nn.Module):
    """ResNet with 8 (or 4) layers and 32 channels, global average pooling and L2
    normalization (section 3.4: equal-norm features make sampling from the
    attention distribution the minimum variance estimator)."""

    def __init__(self, strides=(1, 2, 2, 2), filters=(32, 32, 32, 32)):
        super().__init__()
        self.stem = Conv2dSame(3, filters[0], 3, stride=strides[0], bias=False)
        blocks = []
        cprev = filters[0]
        for s, f in zip(strides[1:], filters[1:]):
            blocks.append(ResNetBlock(cprev, f, s, short=(s != 1 or f != cprev)))
            cprev = f
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cprev)
        self.l2 = L2Normalize()
        keras_init(self)

    def forward(self, x):
        y = self.stem(x)
        y = self.blocks(y)
        y = F.relu(self.bn(y))
        y = y.mean(dim=(2, 3))
        return self.l2(y)


class PlainCNN(nn.Module):
    """Three convolutions + (outside) the linear classifier, i.e. as many
    layers as ResNet-4, but with max pooling between convolutions so the
    receptive field covers a whole sign: 3x3 conv -> 3x3/3 max pool -> 3x3 conv
    -> 3x3/3 max pool -> 5x5 conv gives a 53 px receptive field (ResNet-4: 9 px,
    ResNet-8: 45 px). Global average pooling and L2 normalization as in the
    ResNet feature networks."""

    def __init__(self, channels=32):
        super().__init__()
        c = channels
        self.net = nn.Sequential(
            Conv2dSame(3, c, 3, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            nn.MaxPool2d(3, stride=3, ceil_mode=True),
            Conv2dSame(c, c, 3, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            nn.MaxPool2d(3, stride=3, ceil_mode=True),
            Conv2dSame(c, c, 5, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
        )
        self.l2 = L2Normalize()
        keras_init(self)

    def forward(self, x):
        return self.l2(self.net(x).mean(dim=(2, 3)))


# Location of DINOv3: the code (directory containing the `dinov3` package, e.g. an unpacked
# github.com/facebookresearch/dinov3) and the ConvNeXt-L checkpoint. Precedence: --dinov3_repo / --dinov3_weights
# on the command line (set_dinov3), then the DINOV3_REPO / DINOV3_WEIGHTS environment variables, then these defaults.
_HERE = os.path.dirname(os.path.abspath(__file__))
DINOV3_REPO = os.path.abspath(os.environ.get("DINOV3_REPO", os.path.join(_HERE, "dinov3-main")))
DINOV3_CONVNEXT_L = os.path.abspath(os.environ.get("DINOV3_WEIGHTS", os.path.join(
    _HERE, "weights", "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth")))


def set_dinov3(repo=None, weights=None):
    """Override the DINOv3 code directory and/or checkpoint (None keeps the current value)."""
    global DINOV3_REPO, DINOV3_CONVNEXT_L
    if repo:
        DINOV3_REPO = os.path.abspath(repo)
    if weights:
        DINOV3_CONVNEXT_L = os.path.abspath(weights)


def add_dinov3_args(ap):
    """--dinov3_repo / --dinov3_weights for an argparse parser; apply them with set_dinov3(args.dinov3_repo, args.dinov3_weights)."""
    ap.add_argument("--dinov3_repo", default=None,
                    help=f"directory containing the dinov3 package (default $DINOV3_REPO or {DINOV3_REPO})")
    ap.add_argument("--dinov3_weights", default=None,
                    help=f"DINOv3 ConvNeXt-L checkpoint (default $DINOV3_WEIGHTS or {DINOV3_CONVNEXT_L})")


def dinov3_from_argv(argv):
    """For scripts that read sys.argv directly: removes --dinov3_repo DIR / --dinov3_weights FILE (or --flag=value)
    from argv, applies them with set_dinov3 and returns the remaining arguments."""
    rest, vals, i = [], {}, 0
    while i < len(argv):
        a = argv[i]
        for k in ("--dinov3_repo", "--dinov3_weights"):
            if a == k:
                if i + 1 >= len(argv):
                    raise SystemExit(f"{k} needs a value")
                vals[k] = argv[i + 1]; i += 2; break
            if a.startswith(k + "="):
                vals[k] = a.split("=", 1)[1]; i += 1; break
        else:
            rest.append(a); i += 1
    set_dinov3(vals.get("--dinov3_repo"), vals.get("--dinov3_weights"))
    return rest


class DinoConvNeXtFeatures(nn.Module):
    """Frozen early layers of the DINOv3 ConvNeXt-Large backbone plus a small
    trainable head.

    Trunk: stem (4x4/4) + all 3 stage-1 blocks + the stage-2 downsample + the
    first `stage2_blocks` stage-2 blocks. With 2 stage-2 blocks the theoretical
    receptive field is 176 px (central 95% of the gradient: 67 px), stride 8,
    384 channels; a 100x100 patch gives a 12x12 map. The trunk is frozen and run
    without gradients. Head: 1x1 conv to `head_dim` + GELU, global average
    pooling, L2 normalization (unit-norm features, section 3.2.1).
    """

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, stage2_blocks=2, head_dim=256, weights=DINOV3_CONVNEXT_L):
        super().__init__()
        import sys as _sys
        if DINOV3_REPO not in _sys.path:
            _sys.path.insert(0, DINOV3_REPO)
        from dinov3.models.convnext import ConvNeXt, convnext_sizes
        full = ConvNeXt(**convnext_sizes["large"])
        full.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
        self.trunk = nn.Sequential(
            full.downsample_layers[0], *full.stages[0],
            full.downsample_layers[1], *full.stages[1][:stage2_blocks],
        )
        for q in self.trunk.parameters():
            q.requires_grad_(False)
        self.trunk.eval()
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1), persistent=False)
        trunk_dim = convnext_sizes["large"]["dims"][1]
        self.head = nn.Sequential(nn.Conv2d(trunk_dim, head_dim, 1), nn.GELU())
        keras_init(self.head)
        self.l2 = L2Normalize()
        self.out_dim = head_dim

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()      # frozen: always inference behaviour
        return self

    def forward(self, x):
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                z = self.trunk((x - self.mean) / self.std)
        z = z.float()
        y = self.head(z)
        return self.l2(y.mean(dim=(2, 3)))


class YoloFeatures(nn.Module):
    """Frozen YOLOv8s layers 0-4 (stride 8, 128 channels) plus the same small trainable head as
    DinoConvNeXtFeatures, so the image-label models (ATS-5, MC mixture) can use the MC-YOLOv8s trunk.
    YOLO takes images in [0, 1] and applies no ImageNet normalization."""

    def __init__(self, head_dim=256, weights=None):
        super().__init__()
        from mc_yolo import YoloTrunk, COCO
        self.trunk = YoloTrunk(weights or COCO, frozen=True).trunk
        for q in self.trunk.parameters():
            q.requires_grad_(False)
        self.trunk.eval()
        trunk_dim = 128
        self.head = nn.Sequential(nn.Conv2d(trunk_dim, head_dim, 1), nn.GELU())
        keras_init(self.head)
        self.l2 = L2Normalize()
        self.out_dim = head_dim

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()      # frozen, and its batch norm keeps the COCO statistics
        return self

    def forward(self, x):
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                z = self.trunk(x)
        y = self.head(z.float())
        return self.l2(y.mean(dim=(2, 3)))


def make_feature_network(name):
    if name == "yolov8s":
        return YoloFeatures()
    if name == "resnet8":
        return FeatureNetwork(*FEATURE_CONFIGS[8])
    if name == "resnet4":
        return FeatureNetwork(*FEATURE_CONFIGS[4])
    if name == "cnn":
        return PlainCNN()
    if name == "dinov3_cnxl":
        return DinoConvNeXtFeatures()
    raise ValueError(name)


FEATURE_NETS = ["resnet8", "resnet4", "cnn", "dinov3_cnxl", "yolov8s"]


class ATSModel(nn.Module):
    def __init__(self, n_classes, scale=0.3, n_patches=5, patch_size=(100, 100),
                 entropy=0.05, pan_pixels=100, high_shape=(960, 1280),
                 feature_net="resnet8"):
        super().__init__()
        self.scale = scale
        self.low_shape = (int(high_shape[0] * scale), int(high_shape[1] * scale))
        self.linear_transform = ImageLinearTransform()
        self.pan = ImagePan(pixels=pan_pixels, horizontally=True, vertically=True)
        feature_module = make_feature_network(feature_net)
        self.ats = AttentionSampling(
            attention_network(), feature_module,
            patch_size, n_patches,
            replace=False, receptive_field=9, entropy_strength=entropy,
        )
        self.classifier = keras_init(nn.Linear(getattr(feature_module, "out_dim", 32),
                                               n_classes))

    def forward(self, x):
        x_high = self.pan(self.linear_transform(x))
        x_low = resize_images(x_high, self.low_shape)
        features, att, patches = self.ats(x_low, x_high)
        return self.classifier(features), att, patches

    def attention_weight_decay(self, strength=1e-5):
        """Keras l2(1e-5) on the first three attention convolutions."""
        convs = [m for m in self.ats.attention if isinstance(m, nn.Conv2d)][:3]
        return strength * sum((c.weight ** 2).sum() for c in convs)


# ----------------------------------------------------------------- training
def evaluate(model, loader, class_weights, device):
    model.eval()
    correct = n = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).float() / 255.0
            y = y.to(device)
            logits, _, _ = model(x)
            ce = F.cross_entropy(logits, y, reduction="none")
            loss_sum += (ce * class_weights[y]).sum().item()
            correct += (logits.argmax(1) == y).sum().item()
            n += y.numel()
    model.train()
    return 1 - correct / n, loss_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mtsd_sl_1280")
    ap.add_argument("--dataset_json", default="mtsd_speedlimits.json")
    ap.add_argument("--output", default="runs/ats")
    ap.add_argument("--n_patches", type=int, default=5)
    ap.add_argument("--patch_size", type=lambda s: tuple(int(v) for v in s.split("x")),
                    default="100x100")
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--regularizer_strength", type=float, default=0.05)
    ap.add_argument("--pan_pixels", type=int, default=100)
    ap.add_argument("--attention_l2", type=float, default=1e-5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clipnorm", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--decrease_lr_at", type=int, default=75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--uniform", action="store_true",
                    help="replace the attention with a fixed uniform distribution (U-XX baseline)")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_set = SpeedLimits(args.data, args.dataset_json, "train")
    test_set = SpeedLimits(args.data, args.dataset_json, "val")
    print(f"train {len(train_set)}  test {len(test_set)}", flush=True)

    train_loader = ThreadedLoader(train_set, args.batch_size, shuffle=True,
                                  workers=args.workers, seed=args.seed)
    test_loader = ThreadedLoader(test_set, args.batch_size, shuffle=False,
                                 workers=args.workers)

    freqs = train_set.class_frequencies
    class_weights = torch.tensor((1.0 / len(freqs)) / freqs, device=device)
    print("class frequencies", freqs.round(3), "weights", class_weights.cpu().numpy().round(3),
          flush=True)

    model = ATSModel(len(train_set.classes), scale=args.scale,
                     n_patches=args.n_patches, patch_size=args.patch_size,
                     entropy=args.regularizer_strength,
                     pan_pixels=args.pan_pixels,
                     high_shape=train_set.high_shape).to(device)
    if args.uniform:
        for p in model.ats.attention.parameters():
            p.requires_grad_(False)
        with torch.no_grad():                    # constant logits -> uniform
            for m in model.ats.attention:
                if isinstance(m, nn.Conv2d):
                    m.weight.zero_()
                    if m.bias is not None:
                        m.bias.zero_()
        model.ats.entropy_strength = 0.0

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: 1.0 if e < args.decrease_lr_at else 0.1)

    history = []
    t_start = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        tot_loss = tot_ce = correct = n = 0.0
        ent_sum = maxa_sum = nb = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float() / 255.0
            y = y.to(device)
            logits, att, _ = model(x)
            ce = F.cross_entropy(logits, y, reduction="none")
            ce = (ce * class_weights[y]).mean()
            loss = ce + model.ats.attention_regularization
            if not args.uniform:
                loss = loss + model.attention_weight_decay(args.attention_l2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.clipnorm)
            opt.step()
            with torch.no_grad():
                a = att.reshape(att.shape[0], -1)
                ent_sum += (-(a * torch.log(a + 1e-12)).sum(1)).mean().item()
                maxa_sum += a.max(1).values.mean().item()
                nb += 1
            bs = y.numel()
            tot_loss += loss.item() * bs
            tot_ce += ce.item() * bs
            correct += (logits.argmax(1) == y).sum().item()
            n += bs
        sched.step()

        rec = {"epoch": epoch, "train_loss": tot_ce / n,
               "train_error": 1 - correct / n, "seconds": time.time() - t0,
               "attention_entropy": ent_sum / nb, "attention_max": maxa_sum / nb}
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            rec["test_error"], rec["test_loss"] = evaluate(
                model, test_loader, class_weights, device)
        history.append(rec)
        msg = (f"epoch {epoch:4d}  train_loss {rec['train_loss']:.4f}  "
               f"train_err {rec['train_error']:.4f}  "
               f"H(att) {rec['attention_entropy']:.3f}  "
               f"max(att) {rec['attention_max']:.2e}  {rec['seconds']:.1f}s")
        if "test_error" in rec:
            msg += f"  TEST_err {rec['test_error']:.4f}  test_loss {rec['test_loss']:.4f}"
        print(msg, flush=True)
        json.dump({"args": vars(args) | {"patch_size": list(args.patch_size)},
                   "history": history},
                  open(os.path.join(args.output, "history.json"), "w"), indent=1)

    test_error, test_loss = evaluate(model, test_loader, class_weights, device)
    final = {"test_error": test_error, "test_loss": test_loss,
             "train_loss": history[-1]["train_loss"],
             "minutes": (time.time() - t_start) / 60}
    print("FINAL", json.dumps(final), flush=True)
    torch.save(model.state_dict(), os.path.join(args.output, "weights.pt"))
    json.dump({"args": vars(args) | {"patch_size": list(args.patch_size)},
               "history": history, "final": final},
              open(os.path.join(args.output, "history.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
