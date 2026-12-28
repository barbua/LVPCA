"""Assemble outputs/cv_report.md (figures embedded as base64) from the CV result files."""
import base64, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import config as C
OUT = C.OUT_DIR
from cv_analysis import METRICS, GROUPS, SHORT, label, ALPHA, CRITERION, ordered_methods


def b64(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


def winners(T, es):
    lines = []
    for key, cond, step, col, hib, head in METRICS:
        t = T[(T.eval_set == es) & (T.metric == key)]
        if not len(t):
            continue
        best = t.best.iloc[0]; g = lambda m: next(SHORT[n] for n, p in GROUPS if m.startswith(p))
        b = t[t.is_best].iloc[0]
        ties = t[t.not_worse & ~t.is_best].sort_values("method_mean", ascending=not hib)
        tie_txt = "; ".join(f"{g(m)}: {label(m)} ({v:.3f}, p = {p:.2f})" for m, v, p in zip(ties.method, ties.method_mean, ties.p_plain)) or "none"
        lines.append(f"- **{head}**: best {g(best)}: {label(best)} ({b.method_mean:.3f}); not significantly worse: {tie_txt}.")
    return "\n".join(lines)


def findings(S, T):
    v = lambda m, k, es: S[(S.method == m) & (S.metric == k) & (S.eval_set == es)]["mean"].iloc[0]
    ok = T.assign(ok=T.not_worse.astype(int))
    acc = ok[ok.metric.isin(["succ10", "succ100", "wide100", "iouann100"])]
    cnt = acc.groupby("method").ok.sum().sort_values(ascending=False); ntot = acc.groupby("method").ok.size().max()
    full = list(cnt[cnt == ntot].index)
    feat_only = all(m.startswith("feat_") for m in acc[acc.ok == 1].method.unique())
    pix = S[S.method.str.startswith("pix_") & ~S.method.eq("pix_direct_ls")]
    bp = {es: pix[(pix.eval_set == es) & (pix.metric == "succ100")].sort_values("mean").iloc[-1] for es in ("heldout", "test")}
    crbp_miss = acc[(acc.method == "feat_pca_cnn_crbp_ftbptt") & (acc.ok == 0)][["eval_set", "header"]].values.tolist()
    t_cs = T[(T.method == "feat_pca_linear_classic_search") & (T.metric == "center100") & (T.eval_set == "heldout")].iloc[0]
    pp = S[(S.method == "pix_pred_cnn_bptt") & (S.metric == "succ10") & (S.eval_set == "test")].iloc[0]
    lines = [
        "## Findings",
        f"1. **Only DINOv3-feature fitters reach the top on success and IoU.** "
        + ("Every method that is best or not significantly worse on success@10, success@100, wide-start success@100 or IoU vs annotation is a feature method; " if feat_only else "")
        + f"all pixel-space methods are significantly worse on every success metric. The strongest pixel method at step 100 is {label(bp['test'].method)} "
          f"(projected appearance; success@100 {bp['heldout']['mean']:.3f} held-out, {bp['test']['mean']:.3f} test), "
          f"against {v('feat_pca_cnn_bptt', 'succ100', 'heldout'):.3f} / {v('feat_pca_cnn_bptt', 'succ100', 'test'):.3f} for DINOv3 + PCA + CNN BPTT.",
        f"2. **DINOv3 + PCA + CNN is the robust choice.** "
        + ("BPTT is the only method that is best or not significantly worse in all " + str(ntot) + " success/IoU comparisons (4 metrics × 2 evaluation sets). " if full == ["feat_pca_cnn_bptt"] else f"Methods best or tied in all {ntot} success/IoU comparisons: {', '.join(full)}. ")
        + f"The C-RBP fine-tune of the same model has the highest test-set means (success@100 {v('feat_pca_cnn_crbp_ftbptt', 'succ100', 'test'):.3f}, wide {v('feat_pca_cnn_crbp_ftbptt', 'wide100', 'test'):.3f}) "
          f"but is significantly worse than the best on " + "; ".join(f"{h} ({'held-out' if e == 'heldout' else 'test'})" for e, h in crbp_miss) + ".",
        f"3. **A linear regressor on features is competitive near the target but not from far away.** The classic ridge AAM with step search is best or tied for success@10 and success@100 on both evaluation sets "
          f"({v('feat_pca_linear_classic_search', 'succ100', 'heldout'):.3f} held-out, the best mean there), but significantly worse from wide starts "
          f"({v('feat_pca_linear_classic_search', 'wide100', 'test'):.3f} vs {v('feat_pca_cnn_crbp_ftbptt', 'wide100', 'test'):.3f} on test). "
          f"Its center error ({v('feat_pca_linear_classic_search', 'center100', 'heldout'):.4f} box sizes on held-out) is the lowest of the learned/iterative fitters and not significantly worse than direct LS on held-out folds (p = {t_cs.p_plain:.3f}).",
        f"4. **Direct LS is the most precise when it converges, but converges from far fewer starts.** It has the lowest center error "
          f"({v('pix_direct_ls', 'center100', 'heldout'):.4f} held-out, {v('pix_direct_ls', 'center100', 'test'):.4f} test) with success {v('pix_direct_ls', 'succ100', 'test'):.3f} (training-distribution starts) and {v('pix_direct_ls', 'wide100', 'test'):.3f} (wide starts) on test.",
        f"5. **The conv AE does not beat PCA**: on test it is significantly worse than the best on every success metric "
          f"(success@100 {v('feat_ae_cnn_bptt', 'succ100', 'test'):.3f} vs {v('feat_pca_cnn_bptt', 'succ100', 'test'):.3f} for PCA with the same fitter).",
        f"6. **Pixel predicted-appearance CNN BPTT at its original settings (lr 1e-3, clip 10) is unstable**: test success@10 over the 5 splits is {pp.per_split.replace(';', ', ')} "
          f"(mean {pp['mean']:.3f}), while the earlier single split gave 0.848. The lr 1e-4 / clip 1 control trains on every split "
          f"({v('pix_pred_cnn_bptt_lr1e-4', 'succ10', 'test'):.3f} at step 10) but still drifts after the BPTT horizon ({v('pix_pred_cnn_bptt_lr1e-4', 'succ100', 'test'):.3f} at step 100).",
        f"7. **Agreement with the single-split study.** On the fixed test set the CV means are close to the earlier 3-seed means: DINOv3 + PCA + CNN BPTT success@100 {v('feat_pca_cnn_bptt', 'succ100', 'test'):.3f} (earlier 0.908), "
          f"wide {v('feat_pca_cnn_bptt', 'wide100', 'test'):.3f} (0.853); pixel projected CNN BPTT {v('pix_proj_cnn_bptt', 'succ100', 'test'):.3f} (0.838); feature classic search {v('feat_pca_linear_classic_search', 'succ100', 'test'):.3f} (0.915).",
    ]
    return "\n".join(lines)


def main():
    S = pd.read_csv(os.path.join(OUT, "cv_summary.csv")); T = pd.read_csv(os.path.join(OUT, "cv_tests.csv"))
    sm = pd.read_csv(os.path.join(OUT, "splits", "splits_summary.csv")); mm = pd.read_csv(os.path.join(OUT, "splits", "split_models_summary.csv"))
    tab = {es: open(os.path.join(OUT, f"cv_table_{es}.md"), encoding="utf-8").read() for es in ("heldout", "test")}
    nsp = int(S.n_splits.max())
    md = f"""# Cross-validated comparison of all fitters (5 grouped splits)

## Protocol
- **Splits.** The 827 MTSD-train signs are divided into 5 folds by image (all signs of an image share a fold; folds hold {sm.heldout_signs.min()}–{sm.heldout_signs.max()} signs).
  - Split k (seed k) holds out fold k.
  - From the other four folds, 10% of the images (seed k) form the inner validation set for checkpoint selection and early stopping; the rest ({sm.fit_signs.min()}–{sm.fit_signs.max()} signs) are used for fitting.
  - Every model is also evaluated on the fixed MTSD-val test set (116 signs), the test set of the earlier reports.
- **Refit per split:** everything that sees training data:
  - the photometric pixel PCA (k = 20, on fit + inner-val crops);
  - the LS targets, which depend on the pixel model;
  - the DINOv3 channel PCA (192 → 32);
  - the feature PCA and the conv AE;
  - all 22 trained fitters (one seed per split).
  The template geometry (51×48 patch, elliptical mask) is shared by all splits.
- **Evaluation**, as in the earlier reports:
  - starts: 8 per sign from the training distribution and 8 wide starts (±0.5 box, ±40% scale), plus translation and scale sweeps;
  - success: IoU ≥ 0.8 to the LS target;
  - direct LS is the converged 240-iteration coarse-to-fine LM fit, so its value is used at both step 10 and step 100.
- **Significance.** In each table the best method (best mean over the {nsp} splits) is in bold. Methods marked † are not significantly worse than it: the one-sided paired t-test over splits (method worse than best) gives p ≥ {ALPHA}, under the {CRITERION} criterion (no multiple-comparison correction). cv_tests.csv also lists, for every comparison, Holm-adjusted p-values and the Nadeau–Bengio corrected resampled t-test (variance factor 1/J + n_heldout/n_train ≈ 0.25).
- **Per-split models.** Per-split model quantities are stable (Figure 1): pixel PCA retains {mm.pixel_pca_var_k20.min():.3f}–{mm.pixel_pca_var_k20.max():.3f} of the variance at k = 20 and the channel PCA {mm.channel_pca_var_32.min():.3f}–{mm.channel_pca_var_32.max():.3f}; the LS targets reach IoU {mm.ls_iou_ann_heldout.min():.3f}–{mm.ls_iou_ann_heldout.max():.3f} vs annotation on the held-out folds.

![Per-split models]({b64(os.path.join(OUT, "splits", "split_models.png"))})

*Figure 1. Per-split model quantities (one dot per split, bar = mean).*

## Held-out CV folds (mean ± sd over {nsp} splits)
{tab["heldout"]}
**Best and not significantly worse (held-out folds):**
{winners(T, "heldout")}

![Best vs rest, held-out]({b64(os.path.join(OUT, "cv_best_vs_rest_heldout.png"))})

*Figure 2. Paired differences to the best method on the held-out folds (dots = splits, bar = mean).*

## Fixed MTSD-val test set (mean ± sd over {nsp} splits)
{tab["test"]}
**Best and not significantly worse (test set):**
{winners(T, "test")}

![Best vs rest, test]({b64(os.path.join(OUT, "cv_best_vs_rest_test.png"))})

*Figure 3. Paired differences to the best method on the fixed test set.*

{findings(S, T)}

## Caveats
- With 5 splits each paired test has 4 degrees of freedom: "not significantly worse" does not mean equivalent, and differences of about 0.01 in success are usually not resolvable.
- CV training sets overlap (each pair of splits shares 3 of 4 training folds), so the plain paired t-test is optimistic; the corrected test in cv_tests.csv accounts for this.
- One seed per split, so seed variance and split variance are confounded; this is intended for paired comparisons.
- Files: results/{{method}}.csv (one per method, rows appended per split, seed and evaluation set), cv_summary.csv, cv_tests.csv, cv_table_{{heldout,test}}.{{csv,md,tex}}.
"""
    open(os.path.join(OUT, "cv_report.md"), "w", encoding="utf-8").write(md); print("wrote cv_report.md")


if __name__ == "__main__":
    main()
