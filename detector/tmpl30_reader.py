"""Digit reader on template-aligned feature patches (and the unaligned ablation), for one MC partition.

Usage: python tmpl30_reader.py SPLIT [--epochs 30] [--quick]
Inputs: tmpl30/k{k}/align_train_{N128,exhaustive}.npz (tmpl30_align.py on MC train-k images) and the matching
mc_dets2/sp{k}_train_{mode}.npz detections. Label of a detection: class of the ground-truth box it overlaps with
IoU >= 0.5 (best IoU), background (0) otherwise; detections covering an ignore region by >= 50% and matching no
GT are dropped. 10% of the train-k images (numpy seed k + 100) are used for early stopping (selection by val NLL).
Writes tmpl30/k{k}/reader_{aligned,unaligned}.pt and reader_log.json.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
NCLS = 31


class Reader(nn.Module):
    def __init__(self, C=32, w=64, ncls=NCLS, p=0.2):
        super().__init__()
        act = nn.GELU
        self.net = nn.Sequential(nn.Conv2d(C, w, 3, padding=1), act(), nn.Conv2d(w, w, 3, stride=2, padding=1), act(),
                                 nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), act())         # 26x24 -> 7x6
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(2 * w * 7 * 6, 256), act(), nn.Dropout(p), nn.Linear(256, ncls))

    def forward(self, x):
        return self.head(self.net(x.float()))


def iou_np(a, b):
    y0 = np.maximum(a[:, None, 0], b[None, :, 0]); x0 = np.maximum(a[:, None, 1], b[None, :, 1])
    y1 = np.minimum(a[:, None, 2], b[None, :, 2]); x1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(y1 - y0, 0, None) * np.clip(x1 - x0, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter)


def cover_np(a, ig):
    if not len(ig):
        return np.zeros(len(a))
    y0 = np.maximum(a[:, None, 0], ig[None, :, 0]); x0 = np.maximum(a[:, None, 1], ig[None, :, 1])
    y1 = np.minimum(a[:, None, 2], ig[None, :, 2]); x1 = np.minimum(a[:, None, 3], ig[None, :, 3])
    inter = np.clip(y1 - y0, 0, None) * np.clip(x1 - x0, 0, None)
    return (inter / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]).max(1)


def det_labels(keys, img, box, tg):
    """Per detection: GT class (IoU >= 0.5), 0 = background, -1 = drop (ignore region)."""
    lab = np.zeros(len(img), np.int64)
    for i in np.unique(img):
        m = np.nonzero(img == i)[0]; e = tg[str(keys[i])]
        g = np.array(e["gt"], float).reshape(-1, 5); ig = np.array(e["ignore"], float).reshape(-1, 4)
        if len(g):
            io = iou_np(box[m], g[:, :4]); j = io.argmax(1); hit = io.max(1) >= 0.5
            lab[m[hit]] = g[j[hit], 4].astype(np.int64)
        else:
            hit = np.zeros(len(m), bool)
        drop = (~hit) & (cover_np(box[m], ig) >= 0.5)
        lab[m[drop]] = -1
    return lab


def main():
    import tmpl30_common as C
    import pandas as pd
    split = int(sys.argv[1]); quick = "--quick" in sys.argv
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else (3 if quick else 30)
    KD = os.path.join(HERE, "tmpl30", f"k{split}"); dev = "cuda"
    tg = json.load(open(os.path.join(C.MC, "det_targets_allsl.json")))["train"]
    sdir = os.path.join(C.MC, "splits", f"allsl_seed{split}")
    k_tr = sorted(set(pd.read_csv(os.path.join(sdir, "train.csv")).key))
    rng = np.random.default_rng(split + 100); arr = np.array(k_tr); rng.shuffle(arr); k_val = set(arr[: len(arr) // 10])
    X = {"aligned": [], "unaligned": []}; Y = []; V = []
    for mode in ("N128", "exhaustive"):
        sfx = "_quick" if quick else ""
        al = np.load(os.path.join(KD, f"align_train_{mode}{sfx}.npz")); src = np.load(os.path.join(HERE, "mc_dets2", f"sp{split}_train_{mode}.npz"))
        keys = src["keys"]; idx = al["d0_det_index"]
        img, box = src["d0_img"][idx], src["d0_box"][idx]
        lab = det_labels(keys, img, box, tg); keep = lab >= 0
        X["aligned"].append(al["d0_Na"][keep]); X["unaligned"].append(al["d0_Nu"][keep]); Y.append(lab[keep])
        V.append(np.array([str(keys[i]) in k_val for i in img[keep]]))
    Y = np.concatenate(Y); V = np.concatenate(V)
    log = {"split": split, "n_train": int((~V).sum()), "n_val": int(V.sum()), "n_pos": int((Y > 0).sum()),
           "class_counts": np.bincount(Y, minlength=NCLS).tolist(), "readers": {}}
    print({k: v for k, v in log.items() if k != "class_counts"}, flush=True)
    for nm in ("aligned", "unaligned"):
        Xa = torch.from_numpy(np.concatenate(X[nm])).to(dev); Yt = torch.from_numpy(Y).to(dev); Vt = torch.from_numpy(V).to(dev)
        tr_i, va_i = torch.nonzero(~Vt)[:, 0], torch.nonzero(Vt)[:, 0]
        torch.manual_seed(split)
        m = Reader().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        nb = (len(tr_i) + 127) // 128; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * nb)
        best = (1e9, None, 0); hist = []
        for ep in range(epochs):
            m.train(); perm = tr_i[torch.randperm(len(tr_i), device=dev)]
            for b in range(nb):
                ii = perm[b * 128:(b + 1) * 128]
                loss = F.cross_entropy(m(Xa[ii]), Yt[ii], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            m.eval()
            with torch.no_grad():
                lo = torch.cat([m(Xa[va_i[j:j + 512]]) for j in range(0, len(va_i), 512)])
                nll = float(F.cross_entropy(lo, Yt[va_i])); acc = float((lo.argmax(1) == Yt[va_i]).float().mean())
                pos = Yt[va_i] > 0; acc_pos = float((lo.argmax(1)[pos] == Yt[va_i][pos]).float().mean())
            hist.append((ep, nll, acc, acc_pos))
            if nll < best[0]:
                best = (nll, {k: v.detach().clone() for k, v in m.state_dict().items()}, ep)
        torch.save({"state_dict": best[1], "epoch": best[2], "val_nll": best[0]}, os.path.join(KD, f"reader_{nm}.pt"))
        log["readers"][nm] = {"best_epoch": best[2], "val_nll": best[0], "hist": hist}
        h = hist[best[2]]
        print(f"{nm}: best epoch {best[2]} val NLL {h[1]:.4f} acc {h[2]:.4f} acc on signs {h[3]:.4f}", flush=True)
    json.dump(log, open(os.path.join(KD, "reader_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
