"""Reader3 (COCO YOLOv8s trunk layers 0-4, last 2 fine-tuned) on aligned patches of the p3 greedy candidates.

Same model, losses, schedule, jitter, early stopping and data selection as tmpl30_reader2.py (ycf2: --arch yolo --ft 2
--trunk coco), with the patch size as a parameter:
  --size 128 --up 1 : native-resolution 128x128 patches at 1.25x the fitted box (native/k{k}/greedy_{set}_all_rgb128.npz),
                      GT patches jittered from native 320-px crops (sign 99 px; native/gt_crops_train_320.npz)
  --size 64  --up 2 : the original 64x64 patches (tmpl30_yolo_p3/k{k}/greedy_{set}_all_rgb.npz) and 160-px GT crops
                      (tmpl30/gt_crops_train.npz) = retrained ycf2 (control)
Both feed a 128x128 image to the trunk. Usage: python native_reader.py SPLIT --tag TAG --size S --up U [--seed N] [--epochs 15] [--src DIR --out DIR]
  --src DIR: train/apply on other candidates (DIR/k{k}/greedy_{set}_all.npz and _rgb.npz, 64 px), e.g. ./notmpl
  --out DIR: write the reader and log-probabilities under DIR/k{k}/ instead of ./native/k{k}/
            python native_reader.py SPLIT --check   (load the saved ycf2 reader, compare with the saved lpycf2)
Writes native/k{k}/greedy_reader{TAG}.pt, _log.json and greedy_{heldout,test}_all_lp{TAG}.npz.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd
WS = os.getcwd()                       # outputs go to ./native under the working directory
R = os.path.dirname(os.path.abspath(__file__)); PY = R; sys.path.insert(0, R)
os.environ["TMPL30_FEAT"] = "yolo"
import tmpl30_common as C
from tmpl30_reader import det_labels, NCLS
P3 = os.path.join(PY, "tmpl30_yolo_c"); NAT = os.path.join(WS, "native")
_a = sys.argv
SRC = os.path.abspath(_a[_a.index("--src") + 1]) if "--src" in _a else None    # other candidates: SRC/k{k}/greedy_{set}_all{,_rgb}.npz
if "--out" in _a:
    NAT = os.path.abspath(_a[_a.index("--out") + 1])
dev = "cuda"


class Reader3(nn.Module):
    def __init__(self, split, size=64, ncls=NCLS, p=0.3, ft=0, up=2, weights="own"):
        super().__init__()
        from tmpl30_yolo import YoloFront
        self.front = YoloFront(split, up=up, weights=weights).set_ft(ft)
        c = self.front.out_channels; n = (size * up // 8 + 1) // 2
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
    th = jitter_affine(len(x), t, s, asp, gen)
    g = F.affine_grid(th, x.shape, align_corners=False); x = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
    a = 1 + (torch.rand(len(x), 1, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.2; b = (torch.rand(len(x), 1, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.1
    return (a * x + b).clamp(0, 1)


def gt_patches(crops, boxes, gen, size, n_rep=2, margin=1.25):
    """crops (N,3,Sg,Sg) uint8 on GPU, boxes (N,4) [cx,cy,w,h] crop px -> (N*n_rep,3,size,size) jittered aligned patches."""
    N = len(crops); Sg = crops.shape[-1]; idx = torch.arange(N, device=dev).repeat(n_rep)
    b = boxes[idx]; r = lambda m: (torch.rand(len(idx), generator=gen, device=dev) * 2 - 1) * m
    w = b[:, 2] * margin * torch.exp(r(np.log1p(0.08)) + r(0.05) / 2); h = b[:, 3] * margin * torch.exp(r(np.log1p(0.08)) - r(0.05) / 2)
    cx = b[:, 0] + r(0.06) * b[:, 2]; cy = b[:, 1] + r(0.06) * b[:, 3]
    th = torch.zeros(len(idx), 2, 3, device=dev); th[:, 0, 0] = w / Sg; th[:, 1, 1] = h / Sg
    th[:, 0, 2] = cx / (Sg / 2) - 1; th[:, 1, 2] = cy / (Sg / 2) - 1
    out = []
    for c0 in range(0, len(idx), 512):
        sl = slice(c0, c0 + 512)
        g = F.affine_grid(th[sl], (len(th[sl]), 3, size, size), align_corners=False)
        out.append(F.grid_sample(crops[idx[sl]].float() / 255, g, mode="bilinear", padding_mode="border", align_corners=False))
    return torch.cat(out)


def rgb_path(split, set_, size):
    if SRC:
        return os.path.join(SRC, f"k{split}", f"greedy_{set_}_all_rgb.npz")
    return os.path.join(NAT, f"k{split}", f"greedy_{set_}_all_rgb128.npz") if size == 128 else os.path.join(P3, f"k{split}", f"greedy_{set_}_all_rgb.npz")


def apply(m, split, size, tag):
    for set_ in ("heldout", "test"):
        zz = np.load(rgb_path(split, set_, size)); out = {}
        for k in zz.files:
            if k.endswith("_rgb"):
                xr = torch.from_numpy(zz[k]).to(dev).permute(0, 3, 1, 2)
                with torch.no_grad():
                    out[k[:-4] + "_lp"] = torch.cat([torch.log_softmax(m(xr[j:j + 256].float() / 255), 1) for j in range(0, len(xr), 256)]).cpu().numpy()
        if tag:
            np.savez(os.path.join(NAT, f"k{split}", f"greedy_{set_}_all_lp{tag}.npz"), **out)
        yield set_, out


def main():
    a = sys.argv; split = int(a[1]); os.makedirs(os.path.join(NAT, f"k{split}"), exist_ok=True)
    if "--check" in a:
        m = Reader3(split, size=64, ft=2, up=2, weights="coco").to(dev)
        m.load_state_dict(torch.load(os.path.join(P3, f"k{split}", "greedy_readerycf2.pt"), weights_only=False)["state_dict"]); m.eval()
        for set_, out in apply(m, split, 64, None):
            ref = np.load(os.path.join(P3, f"k{split}", f"greedy_{set_}_all_lpycf2.npz"))["d0_lp"]
            print(f"check {set_}: max |lp - saved lpycf2| = {np.abs(out['d0_lp'] - ref).max():.2e}, argmax agree {np.mean(out['d0_lp'].argmax(1) == ref.argmax(1)):.5f}", flush=True)
        return
    epochs = int(a[a.index("--epochs") + 1]) if "--epochs" in a else 15
    tag = a[a.index("--tag") + 1]; SIZE = int(a[a.index("--size") + 1]); UP = int(a[a.index("--up") + 1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else split
    KD = os.path.join(NAT, f"k{split}"); t0 = time.time()
    tg = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))["train"]
    k_tr = sorted(set(pd.read_csv(os.path.join(C.MC, "splits", f"allsl_seed{split}", "train.csv")).key))
    rng = np.random.default_rng(split + 100); arr = np.array(k_tr); rng.shuffle(arr); k_val = set(arr[: len(arr) // 10])
    z = np.load(os.path.join(SRC or P3, f"k{split}", "greedy_train_all.npz")); rgb = np.load(rgb_path(split, "train", SIZE))["d0_rgb"]
    keys = z["keys"]; img = z["d0_img"]; box = z["d0_fit_box"][np.arange(len(img)), z["d0_fam"]]
    lab = det_labels(keys, img, box, tg); keep = lab >= 0
    X = torch.from_numpy(rgb[keep]).to(dev).permute(0, 3, 1, 2).contiguous(); del rgb
    Y = torch.from_numpy(lab[keep]).to(dev); V = torch.from_numpy(np.array([str(keys[i]) in k_val for i in img[keep]])).to(dev)
    tr_i, va_i = torch.nonzero(~V)[:, 0], torch.nonzero(V)[:, 0]
    gfile = os.path.join(NAT, "gt_crops_train_320.npz") if SIZE == 128 else os.path.join(PY, C.GTDIR, "gt_crops_train.npz")
    g = np.load(gfile); sel = np.array([k in set(k_tr) - k_val for k in g["key"]])
    GC = torch.from_numpy(g["images"][sel]).to(dev).permute(0, 3, 1, 2).contiguous(); GB = torch.from_numpy(g["box"][sel]).to(dev); GY = torch.from_numpy(g["cls"][sel]).long().to(dev)
    log = {"split": split, "tag": tag, "size": SIZE, "up": UP, "seed": seed, "n_train_cand": len(tr_i), "n_val_cand": len(va_i),
           "n_pos_cand": int((Y > 0).sum()), "n_gt": int(len(GY)), "gt_file": os.path.basename(gfile)}
    print(log, flush=True)
    torch.manual_seed(seed); gen = torch.Generator(device=dev).manual_seed(seed)
    m = Reader3(split, size=SIZE, ft=2, up=UP, weights="coco").to(dev)
    groups = [{"params": [q for q in m.front.parameters() if q.requires_grad], "lr": 5e-5}, {"params": m.head.parameters(), "lr": 1e-3}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4); max_lr = [5e-5, 1e-3]
    n_per_ep = len(tr_i) + 2 * len(GY); nb = (n_per_ep + 127) // 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=epochs * nb)
    best = (1e9, None, 0); hist = []
    for ep in range(epochs):
        m.train(); Xg = gt_patches(GC, GB, gen, SIZE); Yg = GY.repeat(2)
        perm = torch.randperm(n_per_ep, device=dev, generator=gen)
        for bi in range(nb):
            ii = perm[bi * 128:(bi + 1) * 128]; ic = ii[ii < len(tr_i)]; ig = ii[ii >= len(tr_i)] - len(tr_i)
            xb = [X[tr_i[ic]].float() / 255]; yb = [Y[tr_i[ic]]]
            if len(ig):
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
    log.update(best_epoch=best[2], hist=hist, seconds=time.time() - t0); json.dump(log, open(os.path.join(KD, f"greedy_reader{tag}_log.json"), "w"), indent=1)
    h = hist[best[2]]
    print(f"best epoch {best[2]}: val NLL {h[1]:.4f} speed acc (signs) {h[3]:.4f} signs called bg {h[4]:.4f} bg recall {h[5]:.4f}", flush=True)
    del X, GC
    for set_, _ in apply(m, split, SIZE, tag):
        print("applied ->", set_, flush=True)
    print("done", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
