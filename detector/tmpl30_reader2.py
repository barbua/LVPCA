"""Stronger reader for the greedy detector: aligned RGB patches + pretrained DINOv3 ConvNeXt-L stem..stage 1.

Usage: python tmpl30_reader2.py SPLIT [--epochs 15] [--no_gt] [--tag 2] [--arch dinov3|yolo] [--ft N] [--up 2] [--trunk own|coco] [--apply READER.pt]
With TMPL30_FEAT=yolo the model is Reader3 (frozen trunk of the split-k proposal network + trainable head) and outputs go under tmpl30_yolo/.
Model (Reader2): 64x64 aligned RGB patch -> 2x bicubic -> ImageNet normalization -> DINOv3 stem + stage 0 (frozen)
-> downsample + stage 1 (fine-tuned, lr 5e-5) -> conv 384->128 (3x3, stride 2) -> MLP -> 31 classes (head lr 1e-3).
Training data (MC train-k images only):
  * refined candidates of the greedy detector (tmpl30/k{k}/greedy_train_{N128,all}.npz + _rgb.npz), labeled by
    matching the fitted box to GT (IoU >= 0.5 -> class, else background; ignore-region rule as before), with small
    translation / scale / photometric jitter;
  * every epoch, 2 jittered aligned patches per GT sign (from tmpl30/gt_crops_train.npz; t +-0.06, scale +-8%,
    aspect +-5%), unless --no_gt.
Early stopping on 10% of the train-k images (numpy seed k + 100), candidates only. Then applies the reader to every
greedy_{heldout,test}_{mode}_rgb.npz of the split -> greedy_{set}_{mode}_lp{tag}.npz (d{d}_lp, 31-class log-softmax).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, glob, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
sys.path.insert(0, C.LVPCA)
from feat_aam import Block, LayerNorm2d, CKPT, MEAN, STD
from tmpl30_reader import det_labels, NCLS

dev = "cuda"


class Reader2(nn.Module):
    def __init__(self, ncls=NCLS, p=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 192, 4, stride=4), LayerNorm2d(192))
        self.stage0 = nn.Sequential(*[Block(192) for _ in range(3)])
        self.down1 = nn.Sequential(LayerNorm2d(192), nn.Conv2d(192, 384, 2, stride=2))
        self.stage1 = nn.Sequential(*[Block(384) for _ in range(3)])
        self.head = nn.Sequential(nn.Conv2d(384, 128, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(), nn.Dropout(p),
                                  nn.Linear(128 * 8 * 8, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, ncls))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def load_dinov3(self, ckpt=CKPT):
        sd = torch.load(ckpt, map_location="cpu", weights_only=True); sd = sd.get("model", sd); own = {}
        own.update({"stem.0.weight": sd["downsample_layers.0.0.weight"], "stem.0.bias": sd["downsample_layers.0.0.bias"],
                    "stem.1.weight": sd["downsample_layers.0.1.weight"], "stem.1.bias": sd["downsample_layers.0.1.bias"],
                    "down1.0.weight": sd["downsample_layers.1.0.weight"], "down1.0.bias": sd["downsample_layers.1.0.bias"],
                    "down1.1.weight": sd["downsample_layers.1.1.weight"], "down1.1.bias": sd["downsample_layers.1.1.bias"]})
        for s, nm in ((0, "stage0"), (1, "stage1")):
            for i in range(3):
                for k in ("dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pwconv1.weight", "pwconv1.bias", "pwconv2.weight", "pwconv2.bias", "gamma"):
                    own[f"{nm}.{i}.{k}"] = sd[f"stages.{s}.{i}.{k}"]
        missing, unexpected = self.load_state_dict(own, strict=False)
        assert not unexpected and all(k.startswith(("head", "mean", "std")) for k in missing), (missing, unexpected)
        return self

    def forward(self, x):
        """x (B,3,64,64) in [0,1]."""
        x = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            f = self.stage0(self.stem(x))
        return self.head(self.stage1(self.down1(f)))


class Reader3(nn.Module):
    """Single-backbone reader: the trunk of the split-k proposal network (frozen, tmpl30_yolo.YoloFront) on the 2x-upsampled 64x64
    aligned patch (-> 16x16x128) + a trainable head (two 3x3 convs, the second with stride 2, then an MLP)."""
    def __init__(self, split, ncls=NCLS, p=0.3, ft=0, up=2, weights="own"):
        super().__init__()
        from tmpl30_yolo import YoloFront
        self.front = YoloFront(split, up=up, weights=weights).set_ft(ft)
        c = self.front.out_channels; n = (64 * up // 8 + 1) // 2          # map side after the stride-2 head conv
        self.head = nn.Sequential(nn.Conv2d(c, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Flatten(), nn.Dropout(p), nn.Linear(128 * n * n, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, ncls))

    def forward(self, x):
        return self.head(self.front(x))


def jitter_affine(B, t, s, asp, gen):
    r = lambda m: (torch.rand(B, generator=gen, device=dev) * 2 - 1) * m
    ls = r(np.log1p(s)); la = r(asp); sx, sy = torch.exp(ls + la / 2), torch.exp(ls - la / 2)
    th = torch.zeros(B, 2, 3, device=dev); th[:, 0, 0] = sx; th[:, 1, 1] = sy; th[:, 0, 2] = r(t) * 2; th[:, 1, 2] = r(t) * 2
    return th


def augment(x, gen, t=0.04, s=0.06, asp=0.04):
    """x (B,3,64,64) float in [0,1]: random similarity jitter + brightness/contrast."""
    th = jitter_affine(len(x), t, s, asp, gen)
    g = F.affine_grid(th, x.shape, align_corners=False); x = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
    a = 1 + (torch.rand(len(x), 1, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.2; b = (torch.rand(len(x), 1, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.1
    return (a * x + b).clamp(0, 1)


def gt_patches(crops, boxes, gen, n_rep=2, margin=1.25):
    """crops (N,3,160,160) uint8 on GPU, boxes (N,4) [cx,cy,w,h] crop px -> (N*n_rep,3,64,64) jittered aligned patches."""
    N = len(crops); idx = torch.arange(N, device=dev).repeat(n_rep)
    b = boxes[idx]; r = lambda m: (torch.rand(len(idx), generator=gen, device=dev) * 2 - 1) * m
    w = b[:, 2] * margin * torch.exp(r(np.log1p(0.08)) + r(0.05) / 2); h = b[:, 3] * margin * torch.exp(r(np.log1p(0.08)) - r(0.05) / 2)
    cx = b[:, 0] + r(0.06) * b[:, 2]; cy = b[:, 1] + r(0.06) * b[:, 3]
    th = torch.zeros(len(idx), 2, 3, device=dev); th[:, 0, 0] = w / 160; th[:, 1, 1] = h / 160
    th[:, 0, 2] = cx / 80 - 1; th[:, 1, 2] = cy / 80 - 1
    out = []
    for c0 in range(0, len(idx), 512):
        sl = slice(c0, c0 + 512)
        g = F.affine_grid(th[sl], (len(th[sl]), 3, 64, 64), align_corners=False)
        out.append(F.grid_sample(crops[idx[sl]].float() / 255, g, mode="bilinear", padding_mode="border", align_corners=False))
    return torch.cat(out)


def main():
    a = sys.argv; split = int(a[1]); epochs = int(a[a.index("--epochs") + 1]) if "--epochs" in a else 15
    use_gt = "--no_gt" not in a; tag = a[a.index("--tag") + 1] if "--tag" in a else "2"
    FT = int(a[a.index("--ft") + 1]) if "--ft" in a else 0                       # Reader3: fine-tune the last FT trunk layers
    UP = int(a[a.index("--up") + 1]) if "--up" in a else 2                       # Reader3: patch upsampling before the trunk
    TW = a[a.index("--trunk") + 1] if "--trunk" in a else "own"                  # Reader3 trunk weights: own (proposal network) | coco
    ARCH = a[a.index("--arch") + 1] if "--arch" in a else C.FEAT                 # reader type (default: the template backbone)
    APPLY = a[a.index("--apply") + 1] if "--apply" in a else None                # apply a saved reader (no training)
    KD = os.path.join(HERE, C.ROOT, f"k{split}"); t0 = time.time()
    tg = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))["train"]
    k_tr = sorted(set(pd.read_csv(os.path.join(C.MC, "splits", f"allsl_seed{split}", "train.csv")).key))
    rng = np.random.default_rng(split + 100); arr = np.array(k_tr); rng.shuffle(arr); k_val = set(arr[: len(arr) // 10])
    X, Y, V = [], [], []
    for mode in os.environ.get("TMPL30_TRAIN_MODES", "N128,all").split(","):
        z = np.load(os.path.join(KD, f"greedy_train_{mode}.npz")); rgb = np.load(os.path.join(KD, f"greedy_train_{mode}_rgb.npz"))["d0_rgb"]
        keys = z["keys"]; img = z["d0_img"]; box = z["d0_fit_box"][np.arange(len(img)), z["d0_fam"]]
        lab = det_labels(keys, img, box, tg); keep = lab >= 0
        X.append(rgb[keep]); Y.append(lab[keep]); V.append(np.array([str(keys[i]) in k_val for i in img[keep]]))
    X = torch.from_numpy(np.concatenate(X)).to(dev).permute(0, 3, 1, 2).contiguous(); Y = torch.from_numpy(np.concatenate(Y)).to(dev)
    V = torch.from_numpy(np.concatenate(V)).to(dev); tr_i, va_i = torch.nonzero(~V)[:, 0], torch.nonzero(V)[:, 0]
    if use_gt:
        g = np.load(os.path.join(HERE, C.GTDIR, "gt_crops_train.npz")); sel = np.array([k in set(k_tr) - k_val for k in g["key"]])
        GC = torch.from_numpy(g["images"][sel]).to(dev).permute(0, 3, 1, 2).contiguous(); GB = torch.from_numpy(g["box"][sel]).to(dev); GY = torch.from_numpy(g["cls"][sel]).long().to(dev)
    log = {"split": split, "n_train_cand": len(tr_i), "n_val_cand": len(va_i), "n_pos_cand": int((Y > 0).sum()), "n_gt": int(len(GY)) if use_gt else 0, "use_gt": use_gt}
    print({k: v for k, v in log.items()}, flush=True)
    torch.manual_seed(split); gen = torch.Generator(device=dev).manual_seed(split)
    if ARCH == "yolo":                                            # single backbone: detector trunk (frozen, or last FT layers fine-tuned)
        m = Reader3(split, ft=FT, up=UP, weights=TW).to(dev)
        groups = [{"params": m.head.parameters(), "lr": 1e-3}]; max_lr = [1e-3]
        if FT:
            groups.insert(0, {"params": [q for q in m.front.parameters() if q.requires_grad], "lr": 5e-5}); max_lr = [5e-5, 1e-3]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    else:
        m = Reader2().load_dinov3().to(dev)
        for p in list(m.stem.parameters()) + list(m.stage0.parameters()):
            p.requires_grad_(False)
        opt = torch.optim.AdamW([{"params": list(m.down1.parameters()) + list(m.stage1.parameters()), "lr": 5e-5},
                                 {"params": m.head.parameters(), "lr": 1e-3}], weight_decay=1e-4); max_lr = [5e-5, 1e-3]
    if APPLY:
        m.load_state_dict(torch.load(APPLY, weights_only=False)["state_dict"]); m.eval(); log["applied"] = APPLY
    else:
        n_per_ep = len(tr_i) + (2 * len(GY) if use_gt else 0); nb = (n_per_ep + 127) // 128
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=epochs * nb)
        best = (1e9, None, 0); hist = []
        for ep in range(epochs):
            m.train()
            if use_gt:
                Xg = gt_patches(GC, GB, gen); Yg = GY.repeat(2)
            perm = torch.randperm(n_per_ep, device=dev, generator=gen)
            for bi in range(nb):
                ii = perm[bi * 128:(bi + 1) * 128]; ic = ii[ii < len(tr_i)]; ig = ii[ii >= len(tr_i)] - len(tr_i)
                xb = [X[tr_i[ic]].float() / 255]; yb = [Y[tr_i[ic]]]
                if use_gt and len(ig):
                    xb.append(Xg[ig]); yb.append(Yg[ig])
                xb = augment(torch.cat(xb), gen); yb = torch.cat(yb)
                loss = F.cross_entropy(m(xb), yb, label_smoothing=0.05); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            m.eval()
            with torch.no_grad():
                lo = torch.cat([m(X[va_i[j:j + 256]].float() / 255) for j in range(0, len(va_i), 256)]); y = Y[va_i]; pos = y > 0
                nll = float(F.cross_entropy(lo, y))
                h = (ep, nll, float((lo.argmax(1) == y).float().mean()), float((lo[pos][:, 1:].argmax(1) + 1 == y[pos]).float().mean()),
                     float((lo.argmax(1)[pos] == 0).float().mean()), float((lo.argmax(1)[~pos] == 0).float().mean()))
            hist.append(h); print(f"ep {ep}: val NLL {h[1]:.4f} acc {h[2]:.4f} speed acc (signs) {h[3]:.4f} signs called bg {h[4]:.4f} bg recall {h[5]:.4f} | {time.time()-t0:.0f}s", flush=True)
            if nll < best[0]:
                best = (nll, {k: v.detach().clone() for k, v in m.state_dict().items()}, ep)
        m.load_state_dict(best[1]); m.eval()
        torch.save({"state_dict": best[1], "epoch": best[2], "val_nll": best[0]}, os.path.join(KD, f"greedy_reader{tag}.pt"))
        log.update(best_epoch=best[2], hist=hist); json.dump(log, open(os.path.join(KD, f"greedy_reader{tag}_log.json"), "w"), indent=1)
        h = hist[best[2]]
        print(f"best epoch {best[2]}: val NLL {h[1]:.4f} speed acc (signs) {h[3]:.4f} signs called bg {h[4]:.4f} bg recall {h[5]:.4f}", flush=True)
    for f in sorted(glob.glob(os.path.join(KD, "greedy_*_rgb.npz"))):
        nm = os.path.basename(f)[:-8]
        if "_train_" in nm:
            continue
        zz = np.load(f); out = {}
        for k in zz.files:
            if k.endswith("_rgb"):
                xr = torch.from_numpy(zz[k]).to(dev).permute(0, 3, 1, 2)
                with torch.no_grad():
                    out[k[:-4] + "_lp"] = torch.cat([torch.log_softmax(m(xr[j:j + 256].float() / 255), 1) for j in range(0, len(xr), 256)]).cpu().numpy()
        np.savez(os.path.join(KD, f"{nm}_lp{tag}.npz"), **out); print("applied ->", f"{nm}_lp{tag}.npz", flush=True)
    print("done", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
