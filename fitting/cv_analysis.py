"""Paper table from the CV results: per metric and evaluation set, the best method and the methods that are
not significantly worse than it.

Best = best mean over the 5 splits (among methods with all splits). Every other method is compared with it by
paired differences over splits (d = method - best) and a one-sided paired t-test of "method is worse than best".
For positive error metrics (LOG_METRICS) the test uses log values, i.e. error ratios, so that one
diverged split cannot hide a consistent difference. A method is marked "not significantly worse" when p >= ALPHA under CRITERION:
  plain           paired t-test, no multiple-comparison correction (default)
  holm            plain p-values, Holm-adjusted across the comparisons of one metric/eval set
  corrected       Nadeau-Bengio corrected resampled t-test (variance factor 1/J + n_heldout/n_train)
  corrected_holm  corrected p-values, Holm-adjusted
All four p-values are written to cv_tests.csv.
Outputs: outputs/cv_summary.csv, cv_tests.csv, cv_table_{heldout,test}.{csv,md,tex}."""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import results

import config as C
OUT = C.OUT_DIR                     # dataset root (LVPCA_DATASET)
ALPHA, CRITERION = 0.05, "plain"
# key, cond, step, column, higher is better, column header
METRICS = [("succ10", "dist_train", 10, "succ", True, "success @10"),
           ("succ100", "dist_train", 100, "succ", True, "success @100"),
           ("wide100", "dist_wide", 100, "succ", True, "wide-start success @100"),
           ("center100", "dist_train", 100, "center_err", False, "center error @100"),
           ("iouann100", "dist_train", 100, "iou_ann", True, "IoU vs annotation @100")]
if C.DATASET == "speed":              # class-labelled dataset: class-balanced (macro) success over classes
    METRICS += [("macro100", "dist_train|macro", 100, "succ", True, "class-balanced success @100"),
                ("macrowide100", "dist_wide|macro", 100, "succ", True, "class-balanced wide-start success @100")]
LOG_METRICS = {"center100"}     # positive error metrics: paired test on log values (error ratios)
LS_METHOD = "pix_direct_ls"      # converged direct LS (240 LM iterations): its single result is used at every step
GROUPS = [("Pixels, predicted appearance", "pix_pred_"), ("Pixels, projected appearance", "pix_proj_"),
          ("DINOv3 features, projected appearance", "feat_"), ("Direct least squares", "pix_direct")]
LABELS = {
    "pix_pred_linear_classic_search": "linear, classic AAM (step search)", "pix_pred_linear_classic_dynamics": "linear ridge, plain dynamics",
    "pix_pred_linear_bptt": "linear, BPTT", "pix_pred_linear_rbp": "linear, RBP", "pix_pred_linear_crbp": "linear, C-RBP",
    "pix_pred_cnn_bptt": "CNN, BPTT", "pix_pred_cnn_bptt_lr1e-4": "CNN, BPTT (lr 1e-4, clip 1)", "pix_pred_cnn_rbp": "CNN, RBP",
    "pix_pred_cnn_crbp": "CNN, C-RBP", "pix_pred_cnn_crbp_ftbptt": "CNN, C-RBP from BPTT",
    "pix_proj_linear_classic_search": "linear, classic AAM (step search)", "pix_proj_linear_classic_dynamics": "linear ridge, plain dynamics",
    "pix_proj_linear_bptt": "linear, BPTT", "pix_proj_cnn_bptt": "CNN, BPTT", "pix_proj_cnn_rbp": "CNN, RBP",
    "pix_proj_cnn_crbp": "CNN, C-RBP", "pix_proj_cnn_crbp_ftbptt": "CNN, C-RBP from BPTT",
    "feat_pca_linear_classic_search": "PCA, linear, classic AAM (step search)", "feat_pca_linear_classic_dynamics": "PCA, linear ridge, plain dynamics",
    "feat_pca_linear_bptt": "PCA, linear, BPTT", "feat_pca_linear_crbp_ftbptt": "PCA, linear, C-RBP from BPTT",
    "feat_pca_cnn_bptt": "PCA, CNN, BPTT", "feat_pca_cnn_crbp_ftbptt": "PCA, CNN, C-RBP from BPTT",
    "feat_ae_cnn_bptt": "conv AE, CNN, BPTT", "feat_ae_cnn_crbp_ftbptt": "conv AE, CNN, C-RBP from BPTT",
    "pix_direct_ls": "coarse-to-fine LM, 240 iterations"}


def label(m):
    return LABELS.get(m, m)


def metric_table(df, cond, step, col, eval_set):
    d = df[(df.eval_set == eval_set) & (df.cond == cond) & ((df.step == step) | (df.method == LS_METHOD))]
    return d.pivot_table(index="method", columns="split", values=col, aggfunc="last")


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = np.where(~np.isnan(p))[0]
    run = 0.0
    for r, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, (len(ok) - r) * p[i])); out[i] = run
    return out


def n_ratio():
    sm = pd.read_csv(os.path.join(OUT, "splits", "splits_summary.csv"))
    return float((sm.heldout_signs / (sm.fit_signs + sm.val_signs)).mean())


def one_sided_worse(d, hib, rho):
    """p-values (plain, corrected) for H1: method worse than best, from paired differences d = method - best."""
    J = len(d); w = -d if hib else d                  # w > 0 means worse
    md, sd = w.mean(), w.std(ddof=1)
    if sd == 0:
        p = 0.0 if md > 0 else 1.0
        return p, p
    tp = md / (sd / np.sqrt(J)); tc = md / np.sqrt((1 / J + rho) * sd ** 2)
    return float(stats.t.sf(tp, J - 1)), float(stats.t.sf(tc, J - 1))


def analyse(df=None):
    df = results.load() if df is None else df
    df = df[~df.cond.astype(str).str.contains("@")]
    rho = n_ratio(); summ, tests = [], []
    for key, cond, step, col, hib, head in METRICS:
        for es in ("heldout", "test"):
            t = metric_table(df, cond, step, col, es)
            for m, r in t.iterrows():
                v = r.dropna().values
                summ.append(dict(metric=key, header=head, eval_set=es, method=m, n_splits=len(v), mean=v.mean(),
                                 sd=v.std(ddof=1) if len(v) > 1 else np.nan, min=v.min(), max=v.max(),
                                 per_split=";".join(f"{x:.4f}" for x in v)))
            full = t.dropna(); nsp = full.shape[1]
            if len(full) < 2 or nsp < 2:
                continue
            best = full.mean(axis=1).idxmax() if hib else full.mean(axis=1).idxmin()
            rows = []
            tt = np.log(full) if key in LOG_METRICS else full
            for m in full.index:
                d = (full.loc[m] - full.loc[best]).values
                dl = (tt.loc[m] - tt.loc[best]).values
                if m == best:
                    pp = pc = np.nan
                else:
                    pp, pc = one_sided_worse(dl, hib, rho)
                hw = stats.t.ppf(0.975, nsp - 1) * d.std(ddof=1) / np.sqrt(nsp)
                rows.append(dict(metric=key, header=head, eval_set=es, best=best, method=m, is_best=m == best, n_splits=nsp,
                                 method_mean=full.loc[m].mean(), best_mean=full.loc[best].mean(), diff_mean=d.mean(),
                                 ci95_lo=d.mean() - hw, ci95_hi=d.mean() + hw, p_plain=pp, p_corrected=pc,
                                 diffs=";".join(f"{x:.4f}" for x in d)))
            others = [i for i, r in enumerate(rows) if not r["is_best"]]
            for name in ("plain", "corrected"):
                adj = holm([rows[i][f"p_{name}"] for i in others])
                for i, a in zip(others, adj):
                    rows[i][f"p_{name}_holm"] = a
            for r in rows:
                p = r.get({"plain": "p_plain", "holm": "p_plain_holm", "corrected": "p_corrected",
                           "corrected_holm": "p_corrected_holm"}[CRITERION])
                r["not_worse"] = bool(r["is_best"] or p >= ALPHA)
            tests += rows
    S, T = pd.DataFrame(summ), pd.DataFrame(tests)
    S.to_csv(os.path.join(OUT, "cv_summary.csv"), index=False); T.to_csv(os.path.join(OUT, "cv_tests.csv"), index=False)
    return S, T, rho


def ordered_methods(methods):
    out = []
    for _, pre in GROUPS:
        out += [m for m in LABELS if m.startswith(pre) and m in methods]
    return out + sorted(set(methods) - set(out))


def paper_tables(S, T):
    """Per eval set: mean ± sd over splits; best in bold; not significantly worse marked (underline / dagger)."""
    for es in ("heldout", "test"):
        meths = ordered_methods(S[S.eval_set == es].method.unique())
        cells, raw = {}, []
        for key, cond, step, col, hib, head in METRICS:
            for m in meths:
                s = S[(S.eval_set == es) & (S.metric == key) & (S.method == m)]
                t = T[(T.eval_set == es) & (T.metric == key) & (T.method == m)]
                if not len(s):
                    cells[(m, key)] = ("—", "—"); continue
                s = s.iloc[0]; f = ".3f"
                txt = f"{s['mean']:{f}} ± {s['sd']:{f}}"
                best = bool(len(t) and t.iloc[0].is_best); tie = bool(len(t) and t.iloc[0].not_worse and not best)
                md = f"**{txt}**" if best else (f"{txt} †" if tie else txt)
                tex = f"\\textbf{{{s['mean']:{f}}}} $\\pm$ {s['sd']:{f}}" if best else (
                      f"\\underline{{{s['mean']:{f}}}} $\\pm$ {s['sd']:{f}}" if tie else f"{s['mean']:{f}} $\\pm$ {s['sd']:{f}}")
                cells[(m, key)] = (md, tex)
                raw.append(dict(eval_set=es, method=m, label=label(m), metric=key, mean=s["mean"], sd=s["sd"], n_splits=s["n_splits"],
                                best=best, not_significantly_worse=best or tie,
                                p_plain=t.iloc[0].p_plain if len(t) else np.nan))
        pd.DataFrame(raw).to_csv(os.path.join(OUT, f"cv_table_{es}.csv"), index=False)
        heads = [h for *_, h in METRICS]
        md = ["| method | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
        tex = ["\\begin{tabular}{l" + "c" * len(heads) + "}", "\\toprule", "Method & " + " & ".join(heads) + " \\\\", "\\midrule"]
        for gname, pre in GROUPS:
            gm = [m for m in meths if m.startswith(pre)]
            if not gm:
                continue
            md.append(f"| *{gname}* |" + " |" * len(heads))
            tex.append(f"\\multicolumn{{{len(heads) + 1}}}{{l}}{{\\emph{{{gname}}}}} \\\\")
            for m in gm:
                md.append(f"| {label(m)} | " + " | ".join(cells[(m, k)][0] for k, *_ in METRICS) + " |")
                tex.append(f"\\quad {label(m)} & " + " & ".join(cells[(m, k)][1] for k, *_ in METRICS) + " \\\\")
        tex += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(OUT, f"cv_table_{es}.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
        open(os.path.join(OUT, f"cv_table_{es}.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")


SHORT = {"Pixels, predicted appearance": "pixels, pred.", "Pixels, projected appearance": "pixels, proj.",
         "DINOv3 features, projected appearance": "DINOv3", "Direct least squares": "direct LS"}
PRIMARY = ["succ100", "wide100", "macro100", "macrowide100"] if C.DATASET == "speed" else ["succ10", "succ100", "wide100"]


def fig_best_vs_rest(T, es, path=None):
    """Paired differences (method - best) per split for the primary metrics; one figure per evaluation set."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import textwrap
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    meths = ordered_methods(T[T.eval_set == es].method.unique())
    grp = {m: next(SHORT[g] for g, p in GROUPS if m.startswith(p)) for m in meths}
    fig, axs = plt.subplots(1, len(PRIMARY), figsize=(7.2, min(5.6, max(3.4, 1.6 + 0.17 * len(meths)))), sharey=True)
    y = np.arange(len(meths))[::-1]
    for ax, key in zip(axs, PRIMARY):
        t = T[(T.eval_set == es) & (T.metric == key)].set_index("method")
        best = t.best.iloc[0]
        for yi, m in zip(y, meths):
            if m not in t.index:
                continue
            r = t.loc[m]; d = np.array([float(x) for x in r.diffs.split(";")])
            col = "#1b4f72" if r.is_best else ("#5dade2" if r.not_worse else "#b0b0b0")
            ax.scatter(d, np.full(len(d), yi), s=6, color=col, alpha=0.7, lw=0, zorder=2)
            ax.plot([r.diff_mean] * 2, [yi - 0.35, yi + 0.35], color=col, lw=1.6, zorder=3)
        ax.axvline(0, color="#333", lw=0.6)
        ax.set_xscale("symlog", linthresh=0.05, linscale=1.5)
        ax.set_xlim(-1.05, 0.08)
        tk = [-1, -0.05, -0.025, 0, 0.025, 0.05] if len(PRIMARY) == 3 else [-1, -0.05, 0, 0.05]
        ax.set_xticks(tk); ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in tk]); ax.tick_params(axis="x", labelsize=5.5)
        ax.axvspan(-0.05, 0.08, color="#000", alpha=0.03, lw=0)
        hdr = t.header.iloc[0]
        bl = textwrap.fill(f"best: {grp[best]}: {label(best)} (mean {t.loc[best].best_mean:.3f})", 34 if len(PRIMARY) == 3 else 24)
        ax.set_title(f"{textwrap.fill(hdr, 34 if len(PRIMARY) == 3 else 24)}\n{bl}", loc="left", fontsize=6)
    axs[0].set_yticks(y); axs[0].set_yticklabels([f"{grp[m]}: {label(m)}" for m in meths], fontsize=5.5)
    fig.supxlabel("paired difference to the best method (method − best; symlog axis, linear within ±0.05, shaded)", fontsize=7, y=0.075)
    for c, lab in [("#1b4f72", "best (highest mean)"), ("#5dade2", f"not significantly worse (one-sided paired t, p ≥ {ALPHA})"),
                   ("#b0b0b0", "significantly worse")]:
        axs[-1].scatter([], [], s=12, color=c, label=lab)
    fig.legend(*axs[-1].get_legend_handles_labels(), frameon=False, fontsize=6, loc="lower center", ncol=3)
    name = {"heldout": "held-out CV folds", "test": "fixed MTSD-val test set"}[es] + {"sign40": "", "speed": ", 16 speed limits", "yield": ", yield sign"}.get(C.DATASET, "")
    fig.suptitle(f"Paired differences to the best method over 5 splits ({name}; dots = splits, bar = mean)", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6)
    fig.savefig(path or os.path.join(OUT, f"cv_best_vs_rest_{es}.png"), dpi=300); plt.close(fig)


def main():
    S, T, rho = analyse(); paper_tables(S, T)
    for es in ("heldout", "test"):
        fig_best_vs_rest(T, es)
    print(f"criterion {CRITERION}, alpha {ALPHA}, n_heldout/n_train {rho:.3f}; {len(S)} summary rows, {len(T)} test rows")
    return S, T


if __name__ == "__main__":
    main()
