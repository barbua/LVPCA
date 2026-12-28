"""Aggregate the iteration ablation (iters/results/sp{k}_s{T}.json) into the paper table (tab:iters).
Per T: means over five partitions at the held-out tau_s (refinements, GMAC per frame, mAP, box recall, class error), the
mAP difference to T = 3 with a two-sided paired t-test over partitions, and the mAP at the fixed tau_s = 0.005.
Usage: python iters_table.py   (run where ./iters/results exists; writes iters_summary_vs3.csv, iters_per_partition.csv, iters_table_body_vs3.tex)
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, json, glob, numpy as np, pandas as pd
from scipy import stats


YOLO = {k: json.load(open(os.path.join(RP.MC, "runs", r, "test_metrics.json")))["mAP"]
        for k, r in enumerate(["yolov8s0", "yolov8s_sp1", "yolov8s_sp2", "yolov8s_sp3", "yolov8s_sp4"])}


def main():
    rows = []
    for f in glob.glob(os.path.join("iters", "results", "sp*_s*.json")):
        r = json.load(open(f)); t = r["taus"][r["heldout_tau"]]["test"]; f5 = r["taus"]["0.005"]["test"]
        rows.append(dict(split=r["split"], T=r["steps"], tau_s=float(r["heldout_tau"]), gmac_ref=r["gmac_per_refinement"], refinements=t["refinements_per_image"],
                         gmac=t["gmac_per_frame"], mAP=t["mAP"], box_recall=t["box_recall"], class_error=t["class_error_signal"], image_error=t["image_error"],
                         mAP_005=f5["mAP"], refinements_005=f5["refinements_per_image"], gmac_005=f5["gmac_per_frame"]))
    P = pd.DataFrame(rows).sort_values(["T", "split"])
    # GMAC per refinement as in tab:frame_budget (2.29 at T = 20), minus 3 x 0.02255 GMAC per iteration fewer
    P["gmac_ref"] = 2.29 - 3 * (20 - P["T"]) * 0.02255; P["gmac"] = 20.71 + P.refinements * P.gmac_ref; P["gmac_005"] = 20.71 + P.refinements_005 * P.gmac_ref
    P["yolo_mAP"] = P.split.map(YOLO); P.to_csv("iters_per_partition.csv", index=False)
    ref = P[P["T"] == 3].set_index("split"); out = []
    for T, g in P.groupby("T"):
        g = g.set_index("split").loc[ref.index]; d = g.mAP - ref.mAP; d5 = g.mAP_005 - ref.mAP_005
        p = stats.ttest_rel(g.mAP, ref.mAP).pvalue if T != 3 else np.nan; p5 = stats.ttest_rel(g.mAP_005, ref.mAP_005).pvalue if T != 3 else np.nan
        out.append(dict(T=T, gmac_ref=g.gmac_ref.mean(), refinements=g.refinements.mean(), gmac=g.gmac.mean(), mAP=g.mAP.mean(), diff=d.mean(), p=p,
                        n_lower=int((d < 0).sum()), box_recall=g.box_recall.mean(), class_error=g.class_error.mean(),
                        mAP_005=g.mAP_005.mean(), diff_005=d5.mean(), p_005=p5, gmac_005=g.gmac_005.mean(),
                        diff_vs_yolo=(g.mAP - g.yolo_mAP).mean(), p_vs_yolo=stats.ttest_rel(g.mAP, g.yolo_mAP).pvalue))
    S = pd.DataFrame(out); S.to_csv("iters_summary_vs3.csv", index=False); print(S.round(4).to_string())
    fp = lambda p: "" if np.isnan(p) else (f"{p:.2f}" if p >= 0.01 else f"{p:.3f}")
    sg = lambda x: ("$+$" if x >= 0 else "$-$") + f"{abs(x):.3f}"
    lines = []
    for r in S.itertuples():
        dl = "---" if r.T == 3 else f"{sg(r.diff)} ({fp(r.p)})"; d5 = "---" if r.T == 3 else f"{sg(r.diff_005)} ({fp(r.p_005)})"
        lines.append(f"{r.T} & {r.gmac_ref:.2f} & {r.refinements:.2f} & {r.gmac:.1f} & {r.mAP:.3f} & {dl} & {r.box_recall:.3f} & {r.class_error:.3f} & {r.mAP_005:.3f} & {d5} \\\\")
    open("iters_table_body_vs3.tex", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
