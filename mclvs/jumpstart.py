#!/usr/bin/env python
"""Jumpstart the attention network without attention sampling.

Trains the ATS attention + feature networks on 640x480 windows cut from the
960x1280 letterboxed images (no rescaling, so the sign keeps the pixel size it
has in the uncropped image). Instead of sampling 5 patches, the features of
*all* attention cells are computed and averaged under the attention (eq. 1 /
19 of the paper), so the attention network receives the exact gradient rather
than a Monte Carlo estimate. The weights are shape-independent and load
directly into the sampling model.

Signal windows are positioned at random each epoch, always containing the
whole sign; background windows are placed at random.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ats_torch import compute_patch_offsets, extract_patches, resize_images
from ats_torch.ats import multinomial_entropy
from train_mtsd import ATSModel, SpeedLimits, ThreadedLoader
from train_curriculum import center_to_cell, sign_center

CROP_H, CROP_W = 480, 640
PATCH = (100, 100)
RF = 9


# ------------------------------------------------------------------ data
def select(ds, ranks, per_class_bg_offset=0):
    """Signal images ranked by sign size (largest first) within `ranks`, plus
    the same number of background images."""
    out = []
    n_cls = len(ds.classes)
    for c in range(1, n_cls):
        items = sorted([i for i in ds._items if i["label"] == c],
                       key=lambda i: -i["sign_px"])
        out.extend(items[ranks[0]:ranks[1]])
    bg = sorted([i for i in ds._items if i["label"] == 0], key=lambda i: i["key"])
    # 3 classes: as many backgrounds as signs per class (1 background per 3 signal crops); more classes: keep that ratio
    n = ranks[1] - ranks[0] if n_cls == 4 else len(out) // 3
    out.extend(bg[per_class_bg_offset:per_class_bg_offset + n])
    return out


def split_items(args, full):
    """Jumpstart crops: with a held-out split in the dataset file (30-class data), train crops come from the train
    split and held-out crops from the held-out split; otherwise (3-class data) from size ranks of the train split."""
    if "heldout" in json.load(open(args.dataset_json)):
        return select(full, (0, 100)), select(SpeedLimits(args.data, args.dataset_json, "heldout"), (0, 30))
    return select(full, (0, 100)), select(full, (100, 130), per_class_bg_offset=100)


class Crops:
    """640x480 windows from the letterboxed images."""

    def __init__(self, root, items, high_shape, train=True, seed=0):
        self._root = root
        self._items = items
        self._H, self._W = high_shape
        self._train = train
        self._seed = seed
        self._epoch = 0
        self.centers = [sign_center(it["key"], it["label"], self._H, self._W)
                        if it["label"] > 0 else None for it in items]

    def __len__(self):
        return len(self._items)

    def set_epoch(self, e):
        self._epoch = e

    def window(self, i):
        """Top-left corner of the window for item i (random per epoch when
        training, fixed per item otherwise)."""
        rng = np.random.RandomState(
            (self._seed * 1_000_003 + i * 7919 +
             (self._epoch * 104729 if self._train else 0)) % (2 ** 31))
        it = self._items[i]
        c = self.centers[i]
        if c is None:
            y0 = rng.randint(0, self._H - CROP_H + 1)
            x0 = rng.randint(0, self._W - CROP_W + 1)
            return y0, x0
        half = it["sign_px"] / 2 + 4
        ylo = int(np.ceil(max(0, c[0] + half - CROP_H)))
        yhi = int(np.floor(min(self._H - CROP_H, c[0] - half)))
        xlo = int(np.ceil(max(0, c[1] + half - CROP_W)))
        xhi = int(np.floor(min(self._W - CROP_W, c[1] - half)))
        y0 = rng.randint(ylo, max(ylo, yhi) + 1)
        x0 = rng.randint(xlo, max(xlo, xhi) + 1)
        # a sign touching the image border can push the window outside it
        y0 = min(max(y0, 0), self._H - CROP_H)
        x0 = min(max(x0, 0), self._W - CROP_W)
        return y0, x0

    def crop_center(self, i):
        """Sign center in window coordinates, or None for background."""
        c = self.centers[i]
        if c is None:
            return None
        y0, x0 = self.window(i)
        return (c[0] - y0, c[1] - x0)

    def full_image(self, i):
        it = self._items[i]
        with Image.open(os.path.join(self._root, it["key"] + ".jpg")) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def __getitem__(self, i):
        img = self.full_image(i)
        y0, x0 = self.window(i)
        return np.ascontiguousarray(img[y0:y0 + CROP_H, x0:x0 + CROP_W]), \
            self._items[i]["label"]


# ----------------------------------------------------------------- model
def forward_full(model, x, chunk=1024):
    """Exact attention-weighted expectation over every attention cell."""
    x_high = model.pan(model.linear_transform(x))
    x_low = resize_images(x_high, model.low_shape)
    att = model.ats.attention(x_low)                       # (B, h, w)
    B, h, w = att.shape
    cells = torch.stack(torch.meshgrid(
        torch.arange(h, device=x.device), torch.arange(w, device=x.device),
        indexing="ij"), -1).reshape(1, -1, 2).expand(B, -1, -1)
    offsets = compute_patch_offsets(cells, (h, w), x_low.shape[-2:],
                                    x_high.shape[-2:], PATCH, RF)
    patches = extract_patches(x_high, offsets, PATCH)      # (B, K, C, ph, pw)
    flat = patches.reshape(-1, *patches.shape[2:])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if torch.is_grad_enabled():
            feats = model.ats.feature(flat)
        else:  # inference: bound memory by computing features in chunks
            feats = torch.cat([model.ats.feature(flat[i:i + chunk])
                               for i in range(0, flat.shape[0], chunk)])
    feats = feats.float().reshape(B, h * w, -1)
    features = (att.reshape(B, -1, 1) * feats).sum(1)
    reg = multinomial_entropy(att, model.ats.entropy_strength)
    return model.classifier(features), att, reg


def sign_attention(model, crops, device, radius=2):
    """Peak-attention hit rate and attention mass within a 5x5 cell window of
    the sign, on the fixed (evaluation) windows."""
    model.eval()
    hits, masses = [], []
    with torch.no_grad():
        for i in range(len(crops)):
            if crops.centers[i] is None:
                continue
            x, _ = crops[i]
            xt = (torch.from_numpy(x.copy()).permute(2, 0, 1).unsqueeze(0)
                  .to(device).float() / 255.0)
            x_low = resize_images(xt, model.low_shape)
            a = model.ats.attention(x_low)[0].cpu().numpy()
            cell, _ = center_to_cell(crops.crop_center(i), a.shape,
                                     model.low_shape, (CROP_H, CROP_W), RF)
            r0, r1 = max(0, cell[0] - radius), min(a.shape[0], cell[0] + radius + 1)
            c0, c1 = max(0, cell[1] - radius), min(a.shape[1], cell[1] + radius + 1)
            pk = np.unravel_index(a.argmax(), a.shape)
            hits.append(bool(r0 <= pk[0] < r1 and c0 <= pk[1] < c1))
            masses.append(float(a[r0:r1, c0:c1].sum()))
    model.train()
    return float(np.mean(hits)), float(np.mean(masses))


def accuracy(model, crops, device, batch=8):
    model.eval()
    correct = n = 0
    loss_sum = 0.0
    with torch.no_grad():
        for s in range(0, len(crops), batch):
            xs, ys = zip(*[crops[i] for i in range(s, min(len(crops), s + batch))])
            x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).to(device).float() / 255.0
            y = torch.tensor(ys, device=device)
            logits, _, _ = forward_full(model, x)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            n += len(ys)
    model.train()
    return 1 - correct / n, loss_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mtsd_sl_1280")
    ap.add_argument("--dataset_json", default="mtsd_speedlimits.json")
    ap.add_argument("--output", default="runs/jumpstart")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--regularizer_strength", type=float, default=1e-4)
    ap.add_argument("--attention_l2", type=float, default=1e-5)
    ap.add_argument("--clipnorm", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--feature_net", default="resnet8", choices=["resnet8", "resnet4", "cnn", "dinov3_cnxl", "yolov8s"])
    args = ap.parse_args()

    out = os.path.join(args.output, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"

    full = SpeedLimits(args.data, args.dataset_json, "train")
    root = os.path.join(args.data, "train")
    train_items, held_items = split_items(args, full)
    train = Crops(root, train_items, full.high_shape, train=True, seed=args.seed)
    train_eval = Crops(root, train_items, full.high_shape, train=False, seed=args.seed)
    held = Crops(root, held_items, full.high_shape, train=False, seed=12345)
    print(f"train {len(train)} windows, held-out {len(held)} windows", flush=True)

    model = ATSModel(len(full.classes), n_patches=5, patch_size=PATCH,
                     entropy=args.regularizer_strength, pan_pixels=40,
                     high_shape=(CROP_H, CROP_W),
                     feature_net=args.feature_net).to(dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = ThreadedLoader(train, args.batch_size, shuffle=True,
                            workers=args.workers, seed=args.seed)

    history = []
    for epoch in range(args.epochs):
        train.set_epoch(epoch)
        t0 = time.time()
        tot = correct = n = 0.0
        ent = nb = 0.0
        for x, y in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0
            y = y.to(dev, non_blocking=True)
            logits, att, reg = forward_full(model, x)
            ce = F.cross_entropy(logits, y)
            loss = ce + reg + model.attention_weight_decay(args.attention_l2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clipnorm)
            opt.step()
            tot += ce.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            n += y.numel()
            with torch.no_grad():
                a = att.reshape(att.shape[0], -1)
                ent += (-(a * torch.log(a + 1e-12)).sum(1)).mean().item()
                nb += 1
        rec = {"epoch": epoch, "train_loss": tot / n, "train_error": 1 - correct / n,
               "attention_entropy": ent / nb, "seconds": time.time() - t0}
        if epoch % args.eval_every == args.eval_every - 1 or epoch == args.epochs - 1:
            rec["sign_hit_train"], rec["sign_mass_train"] = sign_attention(model, train_eval, dev)
            rec["sign_hit_held"], rec["sign_mass_held"] = sign_attention(model, held, dev)
            rec["held_error"], rec["held_loss"] = accuracy(model, held, dev)
        history.append(rec)
        msg = (f"epoch {epoch:4d}  loss {rec['train_loss']:.4f}  err {rec['train_error']:.3f}  "
               f"H(att) {rec['attention_entropy']:.3f}  {rec['seconds']:.1f}s")
        if "sign_hit_held" in rec:
            msg += (f"  | sign_hit train {rec['sign_hit_train']:.2f} held {rec['sign_hit_held']:.2f}"
                    f"  held_err {rec['held_error']:.3f}")
        print(msg, flush=True)
        json.dump({"args": vars(args), "history": history},
                  open(os.path.join(out, "history.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(out, "weights.pt"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
