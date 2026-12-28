#!/usr/bin/env python
"""Curriculum training for attention sampling on the MTSD speed-limit task.

Stages are nested and ordered easiest-first (largest signs): 1 image per class,
then 10, then 100, then everything. Each stage initializes from the previous
stage's weights. Test error is evaluated only after the final stage.

Besides the training loss, each stage reports whether the attention is actually
looking at the signs: `sign_hit` is the fraction of signal images whose
highest-attention cell lies within one patch of the annotated sign, and
`sign_mass` is the attention probability inside that window. With very few
images the loss can be driven down by memorizing the background instead, and
these two numbers are what distinguishes the two cases.
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_mtsd import ATSModel, SpeedLimits, ThreadedLoader, evaluate

ANN = "mtsd/mtsd_v2_fully_annotated/annotations"
TARGETS = ["regulatory--maximum-speed-limit-30--g1",
           "regulatory--maximum-speed-limit-40--g1",
           "regulatory--maximum-speed-limit-50--g1"]


# ------------------------------------------------------- sign localization
def sign_center(key, label, H, W):
    """Center of the largest clean target sign, in letterboxed pixel coords."""
    from train_mtsd import SIGN_CENTERS
    if key in SIGN_CENTERS:
        return SIGN_CENTERS[key]
    d = json.load(open(os.path.join(ANN, key + ".json")))
    s = min(W / d["width"], H / d["height"])
    ox, oy = (W - d["width"] * s) / 2, (H - d["height"] * s) / 2
    best, best_a = None, -1.0
    for o in d["objects"]:
        if o["label"] != TARGETS[label - 1]:
            continue
        p = o["properties"]
        if p["occluded"] or p["out-of-frame"] or p["dummy"]:
            continue
        b = o["bbox"]
        a = (b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"])
        if a > best_a:
            best_a = a
            best = ((b["ymin"] + b["ymax"]) / 2 * s + oy,
                    (b["xmin"] + b["xmax"]) / 2 * s + ox)
    return best


def center_to_cell(center, grid, low_shape, high_shape, receptive_field=9):
    """Invert the sample -> patch-center mapping of ats_torch.patches."""
    scale = np.array(high_shape, dtype=np.float64) / np.array(low_shape)
    steps = (np.array(low_shape) - receptive_field) * scale / np.array(grid)
    s = (np.array(center) - (receptive_field / 2) * scale - steps / 2) / steps
    return np.clip(np.round(s), 0, np.array(grid) - 1).astype(int), steps


def attention_on_signs(model, dataset, device, radius=2, max_images=None):
    """Fraction of signal images whose peak attention is near the sign, and the
    attention mass in that window. Evaluated without augmentation."""
    model.eval()
    hits, masses = [], []
    with torch.no_grad():
        for i in range(len(dataset)):
            if max_images is not None and len(hits) >= max_images:
                break
            x, y = dataset[i]
            if y == 0:
                continue
            key = dataset._items[i]["key"]
            H, W = dataset.high_shape
            c = sign_center(key, y, H, W)
            if c is None:
                continue
            xt = (torch.from_numpy(x.copy()).permute(2, 0, 1).unsqueeze(0)
                  .to(device).float() / 255.0)
            _, att, _ = model(xt)
            a = att[0].cpu().numpy()
            cell, _ = center_to_cell(c, a.shape, model.low_shape, (H, W))
            r0, r1 = max(0, cell[0] - radius), min(a.shape[0], cell[0] + radius + 1)
            c0, c1 = max(0, cell[1] - radius), min(a.shape[1], cell[1] + radius + 1)
            peak = np.unravel_index(a.argmax(), a.shape)
            hits.append(bool(r0 <= peak[0] < r1 and c0 <= peak[1] < c1))
            masses.append(float(a[r0:r1, c0:c1].sum()))
    model.train()
    if not hits:
        return float("nan"), float("nan"), 0
    return float(np.mean(hits)), float(np.mean(masses)), len(hits)


# ------------------------------------------------------------------ stages
def make_stage(full, per_class, seed=0):
    """Nested easiest-first subset: `per_class` images of each class, signal
    classes ordered by decreasing sign size."""
    if per_class is None:
        return list(full._items)
    chosen = []
    for cls in range(len(full.classes)):
        items = [it for it in full._items if it["label"] == cls]
        if cls == 0:
            items = sorted(items, key=lambda it: it["key"])
        else:
            items = sorted(items, key=lambda it: -it["sign_px"])
        chosen.extend(items[:per_class])
    return chosen


def run_stage(model, items, full, args, device, stage_name, epochs, batch_size,
              init_from=None):
    ds = SpeedLimits(args.data, args.dataset_json, "train")
    ds._items = items
    loader = ThreadedLoader(ds, batch_size, shuffle=True,
                            workers=args.workers, seed=args.seed)

    freq = ds.class_frequencies
    weights = (1.0 / len(freq)) / np.maximum(freq, 1e-9)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=args.lr)
    history = []
    print(f"\n=== stage {stage_name}: {len(items)} images "
          f"({'init from ' + init_from if init_from else 'random init'}), "
          f"{epochs} epochs, batch {batch_size}", flush=True)
    hit, mass, n_sig = attention_on_signs(model, ds, device)
    print(f"    before: sign_hit {hit:.3f}  sign_mass {mass:.4f}  "
          f"({n_sig} signal images)", flush=True)

    for epoch in range(epochs):
        t0 = time.time()
        tot_ce = correct = n = 0.0
        ent_sum = nb = 0.0
        for x, y in loader:
            x = x.to(device, non_blocking=True).float() / 255.0
            y = y.to(device, non_blocking=True)
            logits, att, _ = model(x)
            ce = F.cross_entropy(logits, y, reduction="none")
            ce = (ce * class_weights[y]).mean()
            loss = ce + model.ats.attention_regularization
            loss = loss + model.attention_weight_decay(args.attention_l2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.clipnorm)
            opt.step()
            bs = y.numel()
            tot_ce += ce.item() * bs
            correct += (logits.argmax(1) == y).sum().item()
            n += bs
            with torch.no_grad():
                a = att.reshape(att.shape[0], -1)
                ent_sum += (-(a * torch.log(a + 1e-12)).sum(1)).mean().item()
                nb += 1
        rec = {"epoch": epoch, "train_loss": tot_ce / n,
               "train_error": 1 - correct / n,
               "attention_entropy": ent_sum / nb, "seconds": time.time() - t0}
        monitor = args.monitor_every and (epoch % args.monitor_every == args.monitor_every - 1)
        if monitor:
            rec["sign_hit"], rec["sign_mass"], _ = attention_on_signs(
                model, ds, device, max_images=args.monitor_images)
        history.append(rec)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            ck = os.path.join(args.output, f"stage_{stage_name}")
            os.makedirs(ck, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(ck, "weights_latest.pt"))
            if getattr(args, "keep_checkpoints", False):
                torch.save(model.state_dict(), os.path.join(ck, f"weights_e{epoch + 1:03d}.pt"))
            json.dump({"stage": stage_name, "epochs_done": epoch + 1, "history": history},
                      open(os.path.join(ck, "history_partial.json"), "w"), indent=1)
        if monitor or epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            msg = (f"    epoch {epoch:4d}  train_loss {rec['train_loss']:.4f}  "
                   f"train_err {rec['train_error']:.4f}  "
                   f"H(att) {rec['attention_entropy']:.3f}  "
                   f"{rec['seconds']:.1f}s")
            if "sign_hit" in rec:
                msg += f"  | sign_hit {rec['sign_hit']:.3f}  sign_mass {rec['sign_mass']:.3f}"
            print(msg, flush=True)

    hit, mass, n_sig = attention_on_signs(model, ds, device)
    print(f"    after:  sign_hit {hit:.3f}  sign_mass {mass:.4f}  "
          f"final train_loss {history[-1]['train_loss']:.4f}", flush=True)

    out = os.path.join(args.output, f"stage_{stage_name}")
    os.makedirs(out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out, "weights.pt"))
    json.dump({"stage": stage_name, "n_images": len(items), "epochs": epochs,
               "batch_size": batch_size, "history": history,
               "sign_hit": hit, "sign_mass": mass, "n_signal": n_sig},
              open(os.path.join(out, "history.json"), "w"), indent=1)
    return history, hit, mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mtsd_sl_1280")
    ap.add_argument("--dataset_json", default="mtsd_speedlimits.json")
    ap.add_argument("--output", default="runs/curriculum")
    ap.add_argument("--stages", default="1,10,100,all")
    ap.add_argument("--epochs", default="400,300,150,200")
    ap.add_argument("--n_patches", type=int, default=5)
    ap.add_argument("--regularizer_strength", type=float, default=1e-4)
    ap.add_argument("--attention_l2", type=float, default=1e-5)
    ap.add_argument("--pan_pixels", type=int, default=100)
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clipnorm", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--evaluate_test", action="store_true")
    ap.add_argument("--monitor_every", type=int, default=0)
    ap.add_argument("--feature_net", default="resnet8", choices=["resnet8", "resnet4", "cnn", "dinov3_cnxl", "yolov8s"])
    ap.add_argument("--monitor_images", type=int, default=300)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--keep_checkpoints", action="store_true",
                    help="also keep weights_eNNN.pt at every save (for held-out checkpoint selection)")
    ap.add_argument("--replace", action="store_true",
                    help="sample patches with replacement (unbiased gradient)")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    full = SpeedLimits(args.data, args.dataset_json, "train")
    model = ATSModel(len(full.classes), scale=args.scale,
                     n_patches=args.n_patches, patch_size=(100, 100),
                     entropy=args.regularizer_strength,
                     pan_pixels=args.pan_pixels,
                     high_shape=full.high_shape,
                     feature_net=args.feature_net).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
        print(f"initialized from {args.init}", flush=True)
    model.ats.replace = args.replace
    print(f"sampling {'with' if args.replace else 'without'} replacement, "
          f"{args.n_patches} patches", flush=True)
    model.train()

    stages = args.stages.split(",")
    epochs = [int(e) for e in args.epochs.split(",")]
    assert len(stages) == len(epochs)

    summary = []
    prev = args.init
    for stage_name, n_ep in zip(stages, epochs):
        per_class = None if stage_name == "all" else int(stage_name)
        items = make_stage(full, per_class, args.seed)
        bs = int(min(32, max(4, len(items))))
        hist, hit, mass = run_stage(model, items, full, args, device,
                                    stage_name, n_ep, bs, init_from=prev)
        summary.append({"stage": stage_name, "n_images": len(items),
                        "final_train_loss": hist[-1]["train_loss"],
                        "final_train_error": hist[-1]["train_error"],
                        "attention_entropy": hist[-1]["attention_entropy"],
                        "sign_hit": hit, "sign_mass": mass})
        prev = os.path.join(args.output, f"stage_{stage_name}", "weights.pt")

    print("\n=== curriculum summary")
    print(f"{'stage':>6} {'images':>7} {'train loss':>11} {'train err':>10} "
          f"{'H(att)':>8} {'sign_hit':>9} {'sign_mass':>10}")
    for s in summary:
        print(f"{s['stage']:>6} {s['n_images']:7d} {s['final_train_loss']:11.4f} "
              f"{s['final_train_error']:10.4f} {s['attention_entropy']:8.3f} "
              f"{s['sign_hit']:9.3f} {s['sign_mass']:10.4f}")

    result = {"summary": summary}
    if args.evaluate_test:
        test = SpeedLimits(args.data, args.dataset_json, "val")
        loader = ThreadedLoader(test, 32, shuffle=False, workers=args.workers)
        freq = full.class_frequencies
        cw = torch.tensor((1.0 / len(freq)) / freq, dtype=torch.float32,
                          device=device)
        err, loss = evaluate(model, loader, cw, device)
        hit, mass, n_sig = attention_on_signs(model, test, device)
        result["test"] = {"test_error": err, "test_loss": loss,
                          "sign_hit": hit, "sign_mass": mass}
        print(f"\nTEST  error {err:.4f}  loss {loss:.4f}  "
              f"sign_hit {hit:.3f}  sign_mass {mass:.4f}", flush=True)

    json.dump(result, open(os.path.join(args.output, "summary.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
