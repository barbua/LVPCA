"""Fusion ('full' arm, re-fitted on held-out) + test metrics for reader variants of the p3 greedy detector.

Usage: python native_eval.py SPLIT TAG [TAG ...]   (TAG 'ycf2' = saved reader; others from native/k{k}/greedy_*_lp{TAG}.npz)
Identical fusion / prefix / NMS code to native_bytes.py (verified to reproduce the saved ycf2 results exactly).
Writes native/results/sp{k}_{TAG}.json: per tau_s, tau_img, held-out mAP, test mAP / frequent / rare, box recall,
image error, class error on images with a sign; 'heldout_tau' = tau_s with the largest held-out mAP.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, collections, numpy as np, torch
WS = os.getcwd(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_bytes as B
NAT = os.path.join(WS, "native")


def metrics(dets, g, ig, lab, tau, freq, rare):
    ap = B.average_precision(dets, g, ig, n_cls=B.NC - 1)
    top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dets]
    pred = [c if s > tau else 0 for s, c in top]; sig = [(p, l) for p, l in zip(pred, lab) if l > 0]
    rec = sum(int((B.box_iou(gg[:, :4], d["boxes"]).max(1).values >= 0.5).sum()) for d, gg in zip(dets, g) if len(gg) and len(d["boxes"]))
    return {"mAP": float(np.mean(list(ap.values()))), "mAP_frequent": float(np.mean([ap[c] for c in freq if c in ap])),
            "mAP_rare": float(np.mean([ap[c] for c in rare if c in ap])), "box_recall": rec / sum(len(gg) for gg in g),
            "image_error": float(np.mean([p != l for p, l in zip(pred, lab)])), "class_error_signal": float(np.mean([p != l for p, l in sig]))}


def run(split, tag):
    KD = os.path.join(B.T, f"k{split}"); H = B.load(KD, "heldout")[0]; Tst = B.load(KD, "test")
    if tag != "ycf2":
        H["lp"] = np.load(os.path.join(NAT, f"k{split}", f"greedy_heldout_all_lp{tag}.npz"))["d0_lp"]
        zt = np.load(os.path.join(NAT, f"k{split}", f"greedy_test_all_lp{tag}.npz"))
        for d, e in enumerate(Tst):
            e["lp"] = zt[f"d{d}_lp"]
    yh = B.det_labels(H["keys"], H["img"], H["box"], B.TG["train"]); m = B.fit_fusion(H, yh)
    gh, ih, lh = B.gts_of(H["keys"], B.TG["train"]); gt_, it_, lt = B.gts_of(Tst[0]["keys"], B.TG["val"])
    ngt = collections.Counter(int(c) for gg in gt_ for c in gg[:, 4].tolist())
    freq = [c for c in range(1, B.NC) if ngt[c] >= 10]; rare = [c for c in range(1, B.NC) if 0 < ngt[c] < 10]
    res = {"split": split, "tag": tag, "taus": {}}
    for tau in B.TAUS:
        kh = B.prefix_mask(H, tau); dh, _ = B.detections(m, H, kh)
        top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
        _, timg = B.best_tau(top, lh); hm = metrics(dh, gh, ih, lh, timg, freq, rare)
        dr = [metrics(B.detections(m, e, B.prefix_mask(e, tau))[0], gt_, it_, lt, timg, freq, rare) for e in Tst]
        res["taus"][str(tau)] = {"tau_img": timg, "heldout_mAP": hm["mAP"], "heldout_image_error": hm["image_error"],
                                 "test": {k: float(np.mean([d[k] for d in dr])) for k in dr[0]}}
    res["heldout_tau"] = max(res["taus"], key=lambda t: res["taus"][t]["heldout_mAP"])
    os.makedirs(os.path.join(NAT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(NAT, "results", f"sp{split}_{tag}.json"), "w"), indent=1)
    t = res["taus"][res["heldout_tau"]]["test"]
    print(f"split {split} {tag:6s} heldout tau_s {res['heldout_tau']}: test mAP {t['mAP']:.4f} recall {t['box_recall']:.4f} "
          f"img err {t['image_error']:.4f} cls err {t['class_error_signal']:.4f}", flush=True)


if __name__ == "__main__":
    for tg in sys.argv[2:]:
        run(int(sys.argv[1]), tg)
