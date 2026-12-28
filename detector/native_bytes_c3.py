"""True native-resolution transmission bytes (L1/L2/L3) for the p3 greedy detector, COCO YOLOv8s reader (lp ycf2).

Re-fits the 'full' fusion of tmpl30_greedy_eval.py on held-out candidates (identical code; reproduces the saved test mAP,
box recall, refinements and tau_img exactly), then counts bytes per test frame.  Native patch pixels: box (or 1.25x box)
in the 960x1280 letterbox frame, clipped to the image content (no padding), scaled by min(2.5, 1/sc) with
sc = min(1280/W, 960/H) the letterbox scale, sides rounded to whole pixels, 8-bit RGB.  Headers: L1 9 B (box + family),
L2 11 B (box + class + score), L3 51 B per record.  The '_25' columns repeat the earlier 2.5x-frame rule (box x 2.5, clipped
to the 2400x3200 frame) for comparison.  Run in the gpu env; writes CSVs into ./native_bytes (nothing written to Data).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, collections, numpy as np, pandas as pd, torch
MC = RP.MC; R = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(R, "tmpl30_yolo_c3")
os.environ.setdefault("YOLO_OFFLINE", "1"); _cwd = os.getcwd(); sys.path[:0] = [R, MC]; os.chdir(MC)
from pyramid_det import average_precision, best_tau, box_iou
os.chdir(_cwd)
from torchvision.ops import batched_nms
import tmpl30_common as C
from tmpl30_reader import det_labels
TG = json.load(open(os.path.join(MC, "det_targets_allsl.json"))); NC = len(C.CLASSES); FAM = torch.tensor(C.FAMILY)
TAUS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]; SIZES = C.image_sizes()


def load(KD, set_, lptag="ycf2"):
    z = np.load(os.path.join(KD, f"greedy_{set_}_all.npz")); zl = np.load(os.path.join(KD, f"greedy_{set_}_all_lp{lptag}.npz")); out = []
    for d in sorted({int(k.split("_")[0][1:]) for k in z.files if k.endswith("_round")}):
        g = lambda k: z[f"d{d}_{k}"]; fam = g("fam"); fb = g("fit_box")
        out.append(dict(keys=z["keys"], n_img=len(z["keys"]), img=g("img"), round=g("round"), box=fb[np.arange(len(fam)), fam], fam=fam,
                        o=g("o"), lq=g("lq"), pi=g("pi"), s=g("s"), mult=g("mult"), lp=zl[f"d{d}_lp"], E0=g("E0"), ET=g("ET"),
                        drift=g("drift"), iou_move=g("iou_move")))
    return out


def feats(e):
    prop = torch.tensor(np.stack([e["o"], e["lq"], np.log(np.maximum(e["pi"], 1e-12)), np.log(e["mult"].astype(np.float32))], 1), dtype=torch.float32)
    E0, ET = np.maximum(e["E0"], 1e-6), np.maximum(e["ET"], 1e-6)
    ph = np.concatenate([np.log(ET)[..., None], np.log(ET / E0)[..., None], np.abs(e["drift"]), (1 - e["iou_move"])[..., None]], -1)
    ph = np.concatenate([ph, (np.arange(3)[None, :] == e["fam"][:, None]).astype(np.float32)[..., None]], -1)
    return torch.tensor(e["lp"], dtype=torch.float32), prop, torch.tensor(ph, dtype=torch.float32)


class Fusion(torch.nn.Module):
    """'full' arm of tmpl30_greedy_eval.Fusion."""
    def __init__(s, nprop=4, nphi=8):
        super().__init__()
        s.b = torch.nn.Parameter(torch.ones(())); s.beta = torch.nn.Parameter(torch.zeros(NC))
        s.w = torch.nn.Parameter(torch.zeros(nprop)); s.gamma = torch.nn.Parameter(torch.zeros(3, nphi))
        s.register_buffer("pm", torch.zeros(nprop)); s.register_buffer("ps", torch.ones(nprop))
        s.register_buffer("fm", torch.zeros(3, nphi)); s.register_buffer("fs", torch.ones(3, nphi))

    def forward(s, lp, prop, ph):
        z = s.b * lp + s.beta; add = torch.zeros(len(z), NC)
        add[:, 1:] += (((prop - s.pm) / s.ps) * s.w).sum(1, keepdim=True)
        g = (((ph - s.fm) / s.fs) * s.gamma).sum(-1); add[:, 1:] += g[:, FAM[1:]]
        return z + add


def fit_fusion(e, y):
    m = Fusion(); lp, prop, ph = feats(e)
    m.pm.copy_(prop.mean(0)); m.ps.copy_(prop.std(0).clamp_min(1e-3)); m.fm.copy_(ph.mean(0)); m.fs.copy_(ph.std(0).clamp_min(1e-3))
    yt = torch.tensor(y); keep = yt >= 0
    opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(lp[keep], prop[keep], ph[keep]), yt[keep]) + 1e-3 * (m.gamma.pow(2).sum() + m.beta.pow(2).sum() + m.w.pow(2).sum())
        loss.backward(); return loss
    opt.step(closure); return m


def prefix_mask(e, tau):
    keep = np.zeros(len(e["img"]), bool)
    order = np.lexsort((e["round"], e["img"])); img = e["img"][order]; s = e["s"][order]
    starts = np.r_[0, np.nonzero(np.diff(img))[0] + 1]; ends = np.r_[starts[1:], len(img)]
    for a, b in zip(starts, ends):
        bad = np.nonzero(s[a:b] < tau)[0]; n = bad[0] if len(bad) else b - a; keep[order[a:a + n]] = True
    return keep


def detections(m, e, keep):
    with torch.no_grad():
        q = torch.softmax(m(*feats(e)), 1)
    sc, cl = q[:, 1:].max(1); cl = cl + 1; box = torch.tensor(e["box"]); img = torch.tensor(e["img"]); kp = torch.tensor(keep)
    dets, idx = [], []
    for i in range(e["n_img"]):
        mi = torch.nonzero((img == i) & kp & (sc >= 0.01))[:, 0]
        if len(mi):
            k = batched_nms(box[mi][:, [1, 0, 3, 2]], sc[mi], cl[mi], 0.5)[:100]; mi = mi[k]
        dets.append({"boxes": box[mi], "scores": sc[mi], "classes": cl[mi]}); idx.append(mi.numpy())
    return dets, idx


def metrics(dets, g, ig, lab, tau, freq, rare):
    ap = average_precision(dets, g, ig, n_cls=NC - 1)
    top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dets]
    pred = [c if s > tau else 0 for s, c in top]
    rec = sum(int((box_iou(gg[:, :4], d["boxes"]).max(1).values >= 0.5).sum()) for d, gg in zip(dets, g) if len(gg) and len(d["boxes"]))
    return {"mAP": float(np.mean(list(ap.values()))), "box_recall": rec / sum(len(gg) for gg in g),
            "image_error": float(np.mean([p != l for p, l in zip(pred, lab)]))}


def gts_of(keys, tg):
    g = [torch.tensor(tg[str(k)]["gt"], dtype=torch.float32).reshape(-1, 5) for k in keys]
    ig = [torch.tensor(tg[str(k)]["ignore"], dtype=torch.float32).reshape(-1, 4) for k in keys]
    return g, ig, [int(tg[str(k)]["label"]) for k in keys]


def setup(k):
    KD = os.path.join(T, f"k{k}"); H = load(KD, "heldout")[0]; Tst = load(KD, "test")
    yh = det_labels(H["keys"], H["img"], H["box"], TG["train"]); m = fit_fusion(H, yh)
    gh, ih, lh = gts_of(H["keys"], TG["train"]); gt_, it_, lt = gts_of(Tst[0]["keys"], TG["val"])
    ngt = collections.Counter(int(c) for gg in gt_ for c in gg[:, 4].tolist())
    freq = [c for c in range(1, NC) if ngt[c] >= 10]; rare = [c for c in range(1, NC) if 0 < ngt[c] < 10]
    return dict(H=H, Tst=Tst, m=m, gh=gh, ih=ih, lh=lh, gt=gt_, it=it_, lt=lt, freq=freq, rare=rare)


def patch_px(box, f=2.5, m=1.0, Hf=2400, Wf=3200, mode="round"):
    """Earlier rule: box x f in the 2400x3200 frame, clipped to the frame, sides rounded."""
    b = np.asarray(box, np.float64) * f
    cy, cx = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2; h, w = (b[:, 2] - b[:, 0]) * m, (b[:, 3] - b[:, 1]) * m
    y0, y1 = np.clip(cy - h / 2, 0, Hf), np.clip(cy + h / 2, 0, Hf); x0, x1 = np.clip(cx - w / 2, 0, Wf), np.clip(cx + w / 2, 0, Wf)
    return np.round(y1 - y0) * np.round(x1 - x0)


def native_px(box, keys, img, m=1.0):
    """True native pixels, capped at the 2.5x frame: box clipped to image content, scaled by min(2.5, 1/sc)."""
    b = np.asarray(box, np.float64); hw = np.array([SIZES[str(keys[i])] for i in img], np.float64).reshape(-1, 2)
    sc = np.minimum(C.W_LB / hw[:, 1], C.H_LB / hw[:, 0]); oy = (C.H_LB - hw[:, 0] * sc) / 2; ox = (C.W_LB - hw[:, 1] * sc) / 2
    f = np.minimum(2.5, 1 / sc)
    cy, cx = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2; h, w = (b[:, 2] - b[:, 0]) * m, (b[:, 3] - b[:, 1]) * m
    y0, y1 = np.clip(cy - h / 2, oy, oy + hw[:, 0] * sc), np.clip(cy + h / 2, oy, oy + hw[:, 0] * sc)
    x0, x1 = np.clip(cx - w / 2, ox, ox + hw[:, 1] * sc), np.clip(cx + w / 2, ox, ox + hw[:, 1] * sc)
    H_, W_ = np.round((y1 - y0) * f), np.round((x1 - x0) * f)
    return H_ * W_, H_, W_, f


def main():
    os.makedirs("native_bytes", exist_ok=True); rows = []
    for k in range(5):
        S = setup(k); hmaps = {}
        for tau in TAUS:
            kh = prefix_mask(S["H"], tau); dh, _ = detections(S["m"], S["H"], kh)
            top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
            _, timg = best_tau(top, S["lh"]); hmaps[tau] = metrics(dh, S["gh"], S["ih"], S["lh"], timg, S["freq"], S["rare"])["mAP"]
            for di_, e in enumerate(S["Tst"]):
                kt = prefix_mask(e, tau); dets, idx = detections(S["m"], e, kt); n = e["n_img"]
                mt = metrics(dets, S["gt"], S["it"], S["lt"], timg, S["freq"], S["rare"])
                di = np.concatenate(idx).astype(int); sc_ = np.concatenate([d["scores"].numpy() for d in dets]); aT = sc_ > timg
                ref = np.nonzero(kt)[0]
                pr = native_px(e["box"][ref], e["keys"], e["img"][ref])[0]; prm = native_px(e["box"][ref], e["keys"], e["img"][ref], 1.25)[0]
                pdd = native_px(e["box"][di], e["keys"], e["img"][di])[0]; pdm = native_px(e["box"][di], e["keys"], e["img"][di], 1.25)[0]
                p25d = patch_px(e["box"][di]); p25r = patch_px(e["box"][ref])
                rows.append(dict(split=k, tau=tau, draw=di_, tau_img=timg, test_mAP=mt["mAP"], box_recall=mt["box_recall"],
                    refinements=len(ref) / n, det01=len(di) / n, detT=aT.sum() / n,
                    L1_nat=(3 * pr + 9).sum() / n, L1m_nat=(3 * prm + 9).sum() / n, L2_01_nat=(3 * pdd + 11).sum() / n,
                    L2m_01_nat=(3 * pdm + 11).sum() / n, L2_T_nat=(3 * pdd[aT] + 11).sum() / n, L2m_T_nat=(3 * pdm[aT] + 11).sum() / n,
                    L1_25=(3 * p25r + 9).sum() / n, L2_01_25=(3 * p25d + 11).sum() / n, L2_T_25=(3 * p25d[aT] + 11).sum() / n,
                    L3_01=51 * len(di) / n, L3_T=51 * aT.sum() / n))
        best = max(hmaps, key=hmaps.get)
        for r in rows:
            if r["split"] == k: r["heldout"] = r["tau"] == best
    out = sys.argv[1] if len(sys.argv) > 1 else "native_bytes/native_bytes_long.csv"
    pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out)


if __name__ == "__main__":
    main()
