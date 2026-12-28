"""Tables tab:sign40 and tab:sign40abl with bold/dagger computed within each table's own rows (Dec 18 2026).
Bold = best mean among the table's rows; dagger = not significantly worse than
that best (one-sided paired t-test over the five splits, p >= 0.05; center error on log scale).
Inputs: fitting/outputs/results/{method}.csv (yolop: frozen COCO YOLOv8s trunk).
Writes sign40_pertable_marks.csv and prints the two LaTeX table bodies."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, numpy as np, pandas as pd
from scipy import stats
RES = os.path.join(RP.FITTING, "outputs", "results"); YOLOP = os.path.join(RES, "yolop_pca_cnn_bptt.csv")
M = [("succ10", "dist_train", 10, "succ", True), ("succ100", "dist_train", 100, "succ", True), ("wide100", "dist_wide", 100, "succ", True),
     ("center100", "dist_train", 100, "center_err", False), ("iouann100", "dist_train", 100, "iou_ann", True)]
LS = "pix_direct_ls"
def per_split(m, cond, step, col):
    d = pd.read_csv(YOLOP if m == "yolop_pca_cnn_bptt" else os.path.join(RES, m + ".csv"))
    d = d[(d.eval_set == "test") & (d.cond == cond) & ((d.step == step) | (d.method == LS))]
    return d.groupby("split")[col].last().sort_index()
MAIN = [("Pixels, projected appearance", [("Linear, classic AAM (step search)", "pix_proj_linear_classic_search"), ("CNN, BPTT", "pix_proj_cnn_bptt")]),
        ("DINOv3 early features, projected appearance", [("Linear, classic AAM (step search)", "feat_pca_linear_classic_search"),
          ("Linear, BPTT", "feat_pca_linear_bptt"), ("CNN, BPTT", "feat_pca_cnn_bptt")]),
        ("YOLOv8s early features, projected appearance", [("CNN, BPTT", "yolop_pca_cnn_bptt")]),
        (None, [("Direct least squares (LM, 240 iterations)", LS)])]
ABL = [("Pixels, projected appearance", [("CNN, BPTT", "pix_proj_cnn_bptt"), ("CNN, RBP", "pix_proj_cnn_rbp"), ("CNN, C-RBP from BPTT", "pix_proj_cnn_crbp_ftbptt")]),
       ("DINOv3 early features", [("PCA, CNN, BPTT", "feat_pca_cnn_bptt"), ("PCA, CNN, C-RBP from BPTT", "feat_pca_cnn_crbp_ftbptt"),
         ("Conv.\\ autoencoder, CNN, BPTT", "feat_ae_cnn_bptt")])]
recs = []
for tname, groups in [("sign40", MAIN), ("sign40abl", ABL)]:
    ms = [m for _, rows in groups for _, m in rows]
    cell = {m: {} for m in ms}
    for key, cond, step, col, hib in M:
        V = {m: per_split(m, cond, step, col) for m in ms}
        best = (max if hib else min)(ms, key=lambda m: V[m].mean())
        for m in ms:
            mu, sd = V[m].mean(), V[m].std(ddof=1); mark, p = "", np.nan
            if m == best: mark = "best"
            else:
                a, b = (np.log(V[m]), np.log(V[best])) if key == "center100" else (V[m], V[best])
                d = (a - b).values if hib else (b - a).values
                p = stats.ttest_1samp(d, 0.0, alternative="less").pvalue; mark = "dagger" if p >= 0.05 else ""
            s = f"{mu:.3f} $\\pm$ {sd:.3f}"
            cell[m][key] = "\\textbf{" + s + "}" if mark == "best" else (s + "$^{\\dagger}$" if mark == "dagger" else s)
            recs.append(dict(table=tname, method=m, metric=key, mean=mu, sd=sd, n=len(V[m]), mark=mark, p_vs_best=p, best=best))
    L = []
    for title, rows in groups:
        L.append("\\midrule")
        if title: L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
        L += [lab + " & " + " & ".join(cell[m][k] for k, *_ in M) + " \\\\" for lab, m in rows]
    print(tname); print("\n".join(L)); print()
pd.DataFrame(recs).to_csv("sign40_pertable_marks.csv", index=False)
