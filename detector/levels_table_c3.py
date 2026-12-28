"""Bytes per 960x1280 frame and box recall at three levels of on-sensor processing (paper table tab:levels).

Held-out operating point of the YOLOv8s template detector (p3 proposals, COCO YOLOv8s reader ycf2), means over the five
partitions; uses the verified fusion re-fit of native_bytes.py (same folder).
  L1  every refinement: 40x40 RGB patch in the fitted box + box (8 B) + family (1 B) = 4,809 B
      (alternative: the reader's 64x64 patch at 1.25x the fitted box, 12,297 B); box recall of the refined boxes
  L2  every detection (score >= 0.01 after NMS, or only those above the image threshold): patch + box + class + score = 4,811 B
  L3  the 51-byte record of each detection
Box recall: fraction of test signs covered with IoU >= 0.5 by a transmitted box. GMAC per frame: arithmetic on the
sensor up to the level (proposals + refinements without the reader for L1; with the reader for L2; + record code for L3). Writes levels_table.csv (cwd).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_bytes_c3 as B

FRAME = 960 * 1280 * 3
# arithmetic on the sensor (GMAC): proposals per frame, per refinement (trunk on 2x crop + projection + 3x3 template
# iterations, as in tab:frame_budget), reader per refinement (COCO YOLOv8s layers 0-4 + head on the 2x 64-px patch,
# counted with forward hooks: 0.170270 GMAC); the record code is 20 x 4800 MACs per detection
GMAC_PROP, GMAC_REF, GMAC_READER, MAC_CODE = 20.71, 1.13555, 0.170270, 20 * 4800


def recall(boxes, g):
    hit = sum(int((B.box_iou(gg[:, :4], torch.as_tensor(b)).max(1).values >= 0.5).sum()) for b, gg in zip(boxes, g) if len(gg) and len(b))
    return hit / sum(len(gg) for gg in g)


def main():
    rows = []
    for k in range(5):
        S = B.setup(k); hm = {}
        for tau in B.TAUS:
            dh, _ = B.detections(S["m"], S["H"], B.prefix_mask(S["H"], tau))
            top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
            _, timg = B.best_tau(top, S["lh"]); hm[tau] = (B.metrics(dh, S["gh"], S["ih"], S["lh"], timg, S["freq"], S["rare"])["mAP"], timg)
        tau = max(hm, key=lambda t: hm[t][0]); timg = hm[tau][1]
        for e in S["Tst"]:
            n = e["n_img"]; kt = B.prefix_mask(e, tau); dets, _ = B.detections(S["m"], e, kt)
            ref = [e["box"][kt & (e["img"] == i)] for i in range(n)]
            above = [{k_: d[k_][d["scores"] > timg] for k_ in ("boxes", "scores", "classes")} for d in dets]
            rows.append(dict(split=k, tau_s=tau, tau_img=timg, refinements=kt.sum() / n,
                             det01=sum(len(d["scores"]) for d in dets) / n, detT=sum(len(d["scores"]) for d in above) / n,
                             recall_refined=recall(ref, S["gt"]), recall_det01=recall([d["boxes"] for d in dets], S["gt"]),
                             recall_detT=recall([d["boxes"] for d in above], S["gt"]),
                             mAP01=B.metrics(dets, S["gt"], S["it"], S["lt"], timg, S["freq"], S["rare"])["mAP"],
                             mAPT=B.metrics(above, S["gt"], S["it"], S["lt"], timg, S["freq"], S["rare"])["mAP"]))
    P = pd.DataFrame(rows); M = P.mean(numeric_only=True)
    g1 = GMAC_PROP + M["refinements"] * (GMAC_REF - GMAC_READER); g2 = GMAC_PROP + M["refinements"] * GMAC_REF
    g3 = g2 + M["det01"] * MAC_CODE / 1e9
    gm = {"frame": np.nan, "L1": g1, "L1 (reader patch)": g1, "L2": g2, "L2 (above image threshold)": g2, "L3": g3, "L3 (above image threshold)": g3}
    lev = [("frame", "letterboxed RGB frame", None, FRAME, None),
           ("L1", "40x40 patch in fitted box + box + family", "refinements", 4809, "recall_refined"),
           ("L1 (reader patch)", "64x64 patch at 1.25x fitted box + box + family", "refinements", 64 * 64 * 3 + 9, "recall_refined"),
           ("L2", "40x40 patch + box + class + score, score >= 0.01", "det01", 4811, "recall_det01"),
           ("L2 (above image threshold)", "40x40 patch + box + class + score", "detT", 4811, "recall_detT"),
           ("L3", "51-byte record, score >= 0.01", "det01", 51, "recall_det01"),
           ("L3 (above image threshold)", "51-byte record", "detT", 51, "recall_detT")]
    out = []
    for nm, what, c, b, r in lev:
        per = M[c] if c else 1.0; bpf = per * b
        out.append(dict(level=nm, sent=what, gmac_per_frame=gm[nm], bytes_per_object=b, objects_per_frame=per, bytes_per_frame=bpf, reduction=FRAME / bpf,
                        box_recall=M[r] if r else np.nan))
    T = pd.DataFrame(out); P.to_csv("levels_per_partition.csv", index=False); T.to_csv("levels_table.csv", index=False)
    print(T.to_string()); print("mAP above image threshold", round(M["mAPT"], 4), "all", round(M["mAP01"], 4))


if __name__ == "__main__":
    main()
