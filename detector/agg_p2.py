"""Five-partition tables of the template detector with the retrained proposal network (TMPL30_VER=_p2).

Inputs: {root}/results_greedy/sp{k}_all_lp{tag}.json ('full' fusion arm) for the arms below; full-image YOLOv8s and the
frozen-backbone YOLOv8s test_metrics.json of detection_data/runs (local evaluations).
Outputs (p2_tables/): ranked_long.csv (arm x partition, held-out threshold), ranked_arms_summary.csv,
operating_points.csv (YOLOv8s templates + COCO reader, every fixed tau), paired_vs_yolov8s.csv, pairwise_arms.csv,
yolov8s_partitions.csv.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, json
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); V = os.environ.get("AGG_VER", "_p2")
OUT = os.path.join(HERE, ("p2_tables" if V == "_p2" else "p3_tables") if V else "p2_tables_old"); os.makedirs(OUT, exist_ok=True)
MC = RP.MC
ARMS = {"cenD": ("tmpl30" + V, "2", "DINOv3 templates, centered crops, DINOv3 reader"),
        "jitD": ("tmpl30_jit" + V, "2", "DINOv3 templates, jittered crops, DINOv3 reader"),
        "yD": ("tmpl30_yolo" + V, "yd", "YOLOv8s templates, DINOv3 reader"),
        "yfro": ("tmpl30_yolo" + V, "y", "YOLOv8s templates, reader on proposal trunk (frozen)"),
        "yft2": ("tmpl30_yolo" + V, "yf", "YOLOv8s templates, reader on proposal trunk (2 layers tuned)"),
        "ycf2": ("tmpl30_yolo" + V, "ycf2", "YOLOv8s templates, COCO YOLOv8s reader (2 layers tuned)")}
GMAC_PROP, GMAC_REF, BYTES = 20.71, 2.29, 51
rows, ops = [], []
for arm, (root, tag, label) in ARMS.items():
    for k in range(5):
        f = os.path.join(HERE, root, "results_greedy", f"sp{k}_all_lp{tag}.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))["arms"]["full"]
        t = max(r, key=lambda x: r[x]["heldout_mAP"]); te = r[t]["test"]
        rows.append(dict(arm=arm, label=label, split=k, tau=float(t), mAP=te["mAP"], box_recall=te["box_recall"], image_error=te["image_error"],
                         class_error=te["class_error_signal"], refinements=te["refinements_per_image"]))
        if arm == "ycf2":
            for tt, v in r.items():
                ops.append(dict(split=k, tau=float(tt), mAP=v["test"]["mAP"], box_recall=v["test"]["box_recall"], class_error=v["test"]["class_error_signal"],
                                refinements=v["test"]["refinements_per_image"]))
L = pd.DataFrame(rows); L.to_csv(os.path.join(OUT, "ranked_long.csv"), index=False)
Y = []
for k in range(5):
    m = json.load(open(os.path.join(MC, "runs", "yolov8s0" if k == 0 else f"yolov8s_sp{k}", "test_metrics.json")))
    fz = os.path.join(MC, "runs", "yolov8s_frozen0" if k == 0 else f"yolov8s_frozen_sp{k}", "test_metrics.json")
    mf = json.load(open(fz))
    Y.append(dict(split=k, mAP=m["mAP"], box_recall=m["box_recall"], class_error=m["class_error_signal"], image_error=m["image_error"],
                  frozen_mAP=mf["mAP"], frozen_box_recall=mf["box_recall"], frozen_class_error=mf["class_error_signal"]))
Y = pd.DataFrame(Y).set_index("split"); Y.to_csv(os.path.join(OUT, "yolov8s_partitions.csv"))
S = L.groupby(["arm", "label"])[["mAP", "box_recall", "image_error", "class_error", "refinements"]].agg(["mean", "std"])
S.columns = ["_".join(c) for c in S.columns]; S = S.reset_index()
S["gmac_frame"] = np.where(S.arm.str.startswith("y"), GMAC_PROP + S.refinements_mean * GMAC_REF, np.nan)
S.to_csv(os.path.join(OUT, "ranked_arms_summary.csv"), index=False)
P = []
for arm in L.arm.unique():
    x = L[L.arm == arm].set_index("split").sort_index()
    for met, ycol in [("mAP", "mAP"), ("class_error", "class_error"), ("box_recall", "box_recall")]:
        d = x[met] - Y.loc[x.index, ycol]
        P.append(dict(arm=arm, metric=met, n=len(d), diff=d.mean(), better=int((d > 0).sum()), p=stats.ttest_rel(x[met], Y.loc[x.index, ycol]).pvalue if len(d) > 1 else np.nan))
pd.DataFrame(P).to_csv(os.path.join(OUT, "paired_vs_yolov8s.csv"), index=False)
X = []
for a, b in [("jitD", "cenD"), ("yD", "jitD"), ("ycf2", "jitD"), ("ycf2", "yD"), ("yfro", "ycf2"), ("yft2", "ycf2"), ("yfro", "yft2")]:
    xa = L[L.arm == a].set_index("split").sort_index(); xb = L[L.arm == b].set_index("split").sort_index()
    sp = sorted(set(xa.index) & set(xb.index))
    for met in ("mAP", "box_recall", "class_error"):
        if len(sp) > 1:
            d = xa.loc[sp, met] - xb.loc[sp, met]
            X.append(dict(a=a, b=b, metric=met, n=len(sp), diff=d.mean(), better=int((d > 0).sum()), p=stats.ttest_rel(xa.loc[sp, met], xb.loc[sp, met]).pvalue))
pd.DataFrame(X).to_csv(os.path.join(OUT, "pairwise_arms.csv"), index=False)
if ops:
    O = pd.DataFrame(ops)
    G = O.groupby("tau")[["mAP", "box_recall", "class_error", "refinements"]].mean().reset_index()
    G["gmac"] = GMAC_PROP + G.refinements * GMAC_REF; G["bytes"] = BYTES * G.refinements
    pv = []
    for tt in G.tau:
        x = O[O.tau == tt].set_index("split").sort_index(); d = x.mAP - Y.loc[x.index, "mAP"]
        pv.append((d.mean(), stats.ttest_rel(x.mAP, Y.loc[x.index, "mAP"]).pvalue if len(d) > 1 else np.nan, int((d > 0).sum())))
    G["diff_vs_yolo"], G["p"], G["better"] = zip(*pv)
    ho = L[L.arm == "ycf2"]
    G = pd.concat([G, pd.DataFrame([dict(tau=np.nan, mAP=ho.mAP.mean(), box_recall=ho.box_recall.mean(), class_error=ho.class_error.mean(),
                                         refinements=ho.refinements.mean(), gmac=GMAC_PROP + ho.refinements.mean() * GMAC_REF,
                                         bytes=BYTES * ho.refinements.mean())])])
    G.to_csv(os.path.join(OUT, "operating_points.csv"), index=False); O.to_csv(os.path.join(OUT, "operating_points_long.csv"), index=False)
pd.set_option("display.width", 220)
print(S.round(4).to_string()); print(pd.DataFrame(P).round(4).to_string()); print(pd.DataFrame(X).round(4).to_string())
if ops:
    print(G.round(4).to_string())
print("YOLOv8s", Y.mean().round(4).to_dict())
