"""Assemble outputs/feat_report.md (figures embedded as base64)."""
import base64, os, sys
import numpy as np
import pandas as pd
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from make_feat_figures import ARMS, ARMS_LIN, SEEDS, vals
OUT = os.path.join(HERE, "outputs")


def b64(n):
    return "data:image/png;base64," + base64.b64encode(open(os.path.join(OUT, n), "rb").read()).decode()


def cell(df, key, cond, step, col, f=".3f"):
    v = vals(df, key, cond, step, col)
    if not len(v) or np.all(np.isnan(v)):
        return "—"
    return f"{v.mean():{f}} [{v.min():{f}}–{v.max():{f}}]"


LIN_SEC = r"""
## Linear regressor instead of the CNN (DINOv3 + PCA)
The CNN is replaced by a linear map d = A vec(r) + b from the masked feature residual (492 positions × 32 channels = 15,744 inputs) to the 4 pose corrections. Three ways of setting A were compared:
- **Classic AAM (Cootes et al. 1998).** Ridge regression of the correction on residuals from 20 random perturbations of each of the 750 training signs. The perturbation range (±0.10 or the training range ±0.30) and the ridge weight (λ · mean diagonal of the Gram matrix, λ ∈ {{0.01, …, 100}}) are chosen on the inner validation split, using IoU after 20 search steps; all three seeds chose ±0.10 and λ = 1. The fitted regressor is evaluated two ways:
  - "search": the step-size search (d, 1.5d, 0.5d, 0.25d), which accepts the first step that lowers the feature residual energy;
  - "plain dynamics": the same update as the learned fitters, with no search.
- **BPTT** from the ridge solution, with the same loss and starts as the CNN, at lr 1e-6. A 1,000-step probe gave inner-val IoU@10 of 0.905 at 1e-6 and 0.898 at 1e-5 (overfitting), and diverged at 1e-4.
- **C-RBP** fine-tuned from BPTT (lr 3e-7, 1,500 steps).

The table has the same layout as above; pixel rows are the projected-appearance pixel models from aam_report.md.

| arm | success, step 10 | success, step 100 | wide starts, step 100 | median center err | median masked pixel RMSE | median ρ(J_pose) | fraction ρ < 1 |
|---|---|---|---|---|---|---|---|
{lin_rows}

![Linear summary]({fig_ls})

*Figure 8. Linear and CNN regressors on pixels and DINOv3 features (step 10 open, step 100 filled; one dot per seed).*

![Linear sweeps]({fig_lsw})

*Figure 9. Success at step 100 against pure translation and scale offsets, linear arms vs CNN.*

![Linear iterations]({fig_li})

*Figure 10. Mean IoU and pose-correction norm over iterations for the linear arms.*

**Findings (linear regressor).**
1. **On features a linear regressor is nearly as good as the CNN.** The classic ridge AAM with step search reaches {cs100:.3f} success at step 100 from training-distribution starts, against {cnn100:.3f} for the CNN. Its median center error ({csce:.3f} box sizes; tied with the ridge plain dynamics) and pixel RMSE ({csr:.1f} levels) are the lowest of all arms. On pixels the same classic AAM reaches {pcs:.3f}, and linear BPTT {plb:.3f}.
2. **Features make even a linear fitter contractive.** The ridge regressor run as plain dynamics has median ρ(J_pose) {cdr:.2f}, with {cdf:.3f} of end states below 1. The pixel linear BPTT fitter has median ρ {plr:.2f} (only {plf:.2f} below 1) and drifts after the BPTT horizon (Figure 10).
3. **The gap to the CNN is capture range.**
   - Wide starts: the classic search reaches {csw:.3f}, ridge plain dynamics {cdw:.3f}, linear BPTT {lbw:.3f}, and the CNN {cnnw:.3f}.
   - Translation sweep: success at 0.45 box sizes is search {s45s:.2f}, linear BPTT {s45b:.2f}, CNN {s45c:.2f}; at 0.5 it is {s50s:.2f}, {s50b:.2f}, {s50c:.2f}.
   - Likely explanation (not tested separately): validation selected the ridge fit on small perturbations, and a single linear map cannot follow the nonlinear residual-to-correction relation far from the target. Near the target the search is the most accurate arm ({s0s:.3f} success at zero offset, against {s0c:.3f} for the CNN).
4. **Gradient training of the linear map mostly reshapes it for the dynamics.** BPTT moves the ridge solution only slightly; all seeds were selected at the first validation checkpoint (iteration 250), and inner-val IoU then declines slowly. Even so, wide-start success rises from {cdw:.3f} (ridge, same dynamics) to {lbw:.3f}. C-RBP fine-tuning changes nothing measurable ({cr100:.3f} at step 100).
"""


def main():
    df = pd.read_csv(os.path.join(OUT, "feat_eval_vs_pixel.csv"))
    fm = torch.load(os.path.join(OUT, "feat_maps.pt")); ev = fm["eigenvalues"]; cev = (ev.cumsum(0) / ev.sum()).numpy()
    ap = torch.load(os.path.join(OUT, "feat_appearance.pt"))
    lsr = df[(df.method == "ls_reference") & (df.cond == "dist_train")].iloc[0]
    lsw = df[(df.method == "ls_reference") & (df.cond == "dist_wide")].iloc[0]
    head = ("| arm | success, step 10 | success, step 100 | IoU vs annotation, step 100 | median center err | median scale err | "
            "median masked pixel RMSE | mean ‖pose corr.‖, step 100 | pose drift 10→100 | median ρ(J_pose) | fraction ρ < 1 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    rows = [f"| {lab} | {cell(df,k,'dist_train',10,'succ')} | {cell(df,k,'dist_train',100,'succ')} | {cell(df,k,'dist_train',100,'iou_ann')} | "
            f"{cell(df,k,'dist_train',100,'center_err')} | {cell(df,k,'dist_train',100,'scale_err')} | {cell(df,k,'dist_train',100,'rmse','.1f')} | "
            f"{cell(df,k,'dist_train',100,'dnorm_pose','.4f')} | {cell(df,k,'dist_train',100,'drift_10_100')} | "
            f"{cell(df,k,'dist_train',100,'rho_median','.2f') if 'search' not in k else '—'} | {cell(df,k,'dist_train',100,'frac_rho_lt1','.2f') if 'search' not in k else '—'} |"
            for k, lab, *_ in ARMS]
    def sw(k, v):
        r = df[(df.method.isin([k.format(x) for x in SEEDS])) & (df.cond == f"sweep_t@{v:.3f}") & (df.step == 100)]
        return r.succ.mean()
    lin = [f"| {lab} | {cell(df,k,'dist_train',10,'succ')} | {cell(df,k,'dist_train',100,'succ')} | {cell(df,k,'dist_wide',100,'succ')} | "
           f"{cell(df,k,'dist_train',100,'center_err')} | {cell(df,k,'dist_train',100,'rmse','.1f')} | "
           f"{cell(df,k,'dist_train',100,'rho_median','.2f') if 'search' not in k else '—'} | {cell(df,k,'dist_train',100,'frac_rho_lt1','.2f') if 'search' not in k else '—'} |"
           for k, lab, *_ in ARMS_LIN]
    wide = [f"| {lab} | {cell(df,k,'dist_wide',10,'succ')} | {cell(df,k,'dist_wide',100,'succ')} | {cell(df,k,'dist_wide',100,'iou')} |" for k, lab, *_ in ARMS]
    m = lambda k, c, s, col="succ": vals(df, k, c, s, col).mean()
    from feat_aam import FeatSpace, load_appearance_models
    _, space, pca, _ = load_appearance_models()
    npos = space.P; cevf20 = float(pca.ev[:20].sum() / pca.ev.sum()) * 100
    evp = np.load(os.path.join(OUT, "sign40_photometric_pca_model.npz"))["eigenvalues"]; cevp20 = float(evp[:20].sum() / evp.sum()) * 100
    md = f"""# Projected-appearance AAM fitting on early DINOv3 ConvNeXt features

## Setup
- **Feature generator:** the stem (4×4 stride-4 conv + LayerNorm) and stage 0 (3 ConvNeXt blocks: 7×7 depthwise conv, LayerNorm, two 1×1 convs) of dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth, frozen. It is applied to each 160×160 context crop upsampled 2× (ImageNet normalization), giving 80×80×192 maps: one feature pixel = 2 crop pixels, and a sign is about 25 feature pixels wide.
- **Channel reduction:** a channel PCA 192 → 32, fitted on {fm['n_pix']:,} feature pixels inside the training-sign boxes, keeps {cev[31]*100:.0f}% of their variance.
- **Canonical feature patch:** 26×24 positions (half the 51×48 pixel patch) with the same box warp (bilinear grid_sample), the inscribed elliptical mask ({npos} positions × 32 channels) and the per-patch normalization N (per-channel mean removed, divided by the pooled std).
- **Appearance models (autoencoders), k = 20:**
  - linear: PCA with the same ridge projection as the pixel model;
  - nonlinear: conv autoencoder (3 conv layers → 20-d code → 2 transposed-conv layers), trained on aligned training patches with ±2% pose jitter, early-stopped on the inner validation split.

  "Projection" is the encode-decode round trip. Held-out unexplained fraction at the LS target: PCA 0.361, AE 0.353 (test). Twenty feature components explain {cevf20:.0f}% of the normalized feature variance; for normalized pixels the corresponding figure is {cevp20:.0f}%.
- **Fitter:** pose-only dynamics p ← p ⊕ 0.5·tanh(R(r(p))/0.5), with r = N(f(p)) − proj(N(f(p))), a 32×26×24 masked residual map. The CNN regressor predicts the 4 pose corrections (center in box units, log width/height).
  - Training targets, starts (±0.3 box, ±25% scale, ±10% aspect), loss (pose error over 10 unrolled steps plus the zero-correction fixed-point term) and validation protocol are the same as for the pixel models.
  - BPTT: lr 1e-4, gradient clip 1.0, 200-step warmup, 3,000 steps.
  - C-RBP: initialized from the same-seed BPTT model, lr 3e-5, 1,500 steps, Neumann K = 20, λ_LCP = 10, λ = 0.9.
  - 3 seeds per arm; checkpoint selection at step 10 on the inner validation split.

![Feature maps]({b64('feat_channels.png')})

*Figure 1. Test crops and their first three channel-PCA feature components (stem + stage 0). The early layers respond to oriented edges and color boundaries; the sign ring and digits stand out.*

![Appearance]({b64('feat_appearance.png')})

*Figure 2. Feature-PCA mean and leading components, plus held-out patches with their PCA and AE reconstructions (first 3 of 32 channels shown as RGB).*

![Landscape]({b64('feat_energy_landscape.png')})

*Figure 3. Unexplained fraction after projection against pose offsets from the LS target (test signs). The feature-space basins are about as wide as the pixel basin (half-rise at about ±0.12 box sizes) but shallower: the plateau is about 3.3× the minimum, against about 5× for pixels.*

![Training]({b64('feat_training_curves.png')})

*Figure 4. Inner-validation IoU at steps 10 and 100 during training. C-RBP continues from the BPTT model after step 3,000.*

## Results on held-out test signs (n = 116)
Training-distribution starts (116 signs × 8). Mean [min–max] over 3 seeds. Pixel rows are the projected-appearance pixel models from aam_report.md; direct LS (240 LM iterations on pixels) reaches success {lsr.succ:.3f}.

{head}
""" + "\n".join(rows) + f"""

**Wider starts** (±0.5 box sizes, ±40% scale, ±15% aspect; direct LS success {lsw.succ:.3f}):

| arm | success, step 10 | success, step 100 | IoU vs LS target, step 100 |
|---|---|---|---|
""" + "\n".join(wide) + f"""

![Summary]({b64('feat_summary.png')})

*Figure 5. Success at step 10 (open) and 100 (filled), one dot per seed; the dash-dot line is direct LS.*

![Sweeps]({b64('feat_success_vs_displacement.png')})

*Figure 6. Success at step 100 against a pure initial translation (8 directions) or a pure scale change.*

![Iterations]({b64('feat_iterations.png')})

*Figure 7. Mean IoU and mean pose-correction norm over 100 iterations.*

## Findings
1. **Early DINOv3 features make the learned fitter more accurate.** With feature PCA appearance, BPTT reaches success {m('feat_bptt_pca_s{}','dist_train',10):.3f} at step 10 and {m('feat_bptt_pca_s{}','dist_train',100):.3f} at step 100; the pixel model reaches {m('bptt_cnn_ls_s{}_proj','dist_train',10):.3f} and {m('bptt_cnn_ls_s{}_proj','dist_train',100):.3f}. The seed ranges do not overlap. The median center error halves ({m('feat_bptt_pca_s{}','dist_train',100,'center_err'):.3f} vs {m('bptt_cnn_ls_s{}_proj','dist_train',100,'center_err'):.3f} box sizes). The median masked pixel RMSE at the final pose ({m('feat_bptt_pca_s{}','dist_train',100,'rmse'):.1f} levels) is below that of direct pixel least squares ({lsr.rmse:.1f}).
2. **The capture range widens most.** From wide starts the feature fitters keep {m('feat_bptt_pca_s{}','dist_wide',100):.3f} success at step 100, against {m('bptt_cnn_ls_s{}_proj','dist_wide',100):.3f} for the pixel model and {lsw.succ:.3f} for direct LS. In the sweeps, success stays near its maximum out to about 0.45 box sizes of translation and across the whole 0.6–1.6 scale range (Figure 6). The pixel model drops beyond about 0.35.
3. **The dynamics are contractive without any explicit penalty.** Even the plain BPTT feature fitters have ρ(J_pose) < 1 at {m('feat_bptt_pca_s{}','dist_train',100,'frac_rho_lt1'):.3f} of end states (median ρ {m('feat_bptt_pca_s{}','dist_train',100,'rho_median'):.2f}; pixel BPTT: {m('bptt_cnn_ls_s{}_proj','dist_train',100,'frac_rho_lt1'):.2f}). Pose drift between steps 10 and 100 is {m('feat_bptt_pca_s{}','dist_train',100,'drift_10_100'):.3f} box sizes, against {m('bptt_cnn_ls_s{}_proj','dist_train',100,'drift_10_100'):.3f} for the pixel model.
4. **C-RBP fine-tuning adds strictness, not accuracy.** It drives the remaining pose correction further toward zero (Figure 7) and reaches ρ < 1 for {m('feat_crbp_pca_s{}_ftbptt','dist_train',100,'frac_rho_lt1'):.3f} of end states. Success changes by about −0.01 ({m('feat_crbp_pca_s{}_ftbptt','dist_train',100):.3f} at step 100), within the seed spread.
5. **The nonlinear autoencoder does not beat PCA.** Conv-AE appearance gives {m('feat_bptt_ae_s{}','dist_train',100):.3f} success at step 100 against {m('feat_bptt_pca_s{}','dist_train',100):.3f} for PCA, with a larger center error ({m('feat_bptt_ae_s{}','dist_train',100,'center_err'):.3f} vs {m('feat_bptt_pca_s{}','dist_train',100,'center_err'):.3f}). This matches its nearly identical held-out reconstruction error (0.353 vs 0.361). With 750 training signs, a 20-d nonlinear code is not more expressive than the linear one, and it overfits after about 1,000 steps.
6. **Ceiling.** At zero initial offset the feature fitters settle at about 0.90 success against the pixel LS target, not 1.0. Their fixed points are defined by feature-space residuals and sit slightly off the pixel-defined LS optimum for about 10% of signs. IoU against the raw annotation ({m('feat_bptt_pca_s{}','dist_train',100,'iou_ann'):.3f}) is the less target-dependent measure.

""" + LIN_SEC.format(lin_rows="\n".join(lin), fig_ls=b64('feat_linear_summary.png'), fig_lsw=b64('feat_linear_sweeps.png'),
        fig_li=b64('feat_linear_iterations.png'),
        cs100=m('feat_classic_linear_pca_s{}_search','dist_train',100), cnn100=m('feat_bptt_pca_s{}','dist_train',100),
        csce=m('feat_classic_linear_pca_s{}_search','dist_train',100,'center_err'), csr=m('feat_classic_linear_pca_s{}_search','dist_train',100,'rmse'),
        pcs=m('classic_linear_ls_s{}_proj_search','dist_train',100), plb=m('bptt_linear_ls_s{}_proj','dist_train',100),
        cdr=m('feat_classic_linear_pca_s{}_dynamics','dist_train',100,'rho_median'), cdf=m('feat_classic_linear_pca_s{}_dynamics','dist_train',100,'frac_rho_lt1'),
        plr=m('bptt_linear_ls_s{}_proj','dist_train',100,'rho_median'), plf=m('bptt_linear_ls_s{}_proj','dist_train',100,'frac_rho_lt1'),
        csw=m('feat_classic_linear_pca_s{}_search','dist_wide',100), cdw=m('feat_classic_linear_pca_s{}_dynamics','dist_wide',100),
        lbw=m('feat_bptt_linear_pca_s{}','dist_wide',100), cnnw=m('feat_bptt_pca_s{}','dist_wide',100),
        s45s=sw('feat_classic_linear_pca_s{}_search',0.45), s45b=sw('feat_bptt_linear_pca_s{}',0.45), s45c=sw('feat_bptt_pca_s{}',0.45),
        s50s=sw('feat_classic_linear_pca_s{}_search',0.5), s50b=sw('feat_bptt_linear_pca_s{}',0.5), s50c=sw('feat_bptt_pca_s{}',0.5),
        s0s=sw('feat_classic_linear_pca_s{}_search',0.0), s0c=sw('feat_bptt_pca_s{}',0.0),
        cr100=m('feat_crbp_linear_pca_s{}_ftbptt','dist_train',100)) + f"""
## Caveats
- Only the first stage (stride 4) is used. Deeper stages would give 6 or fewer feature pixels across a sign at this crop scale. The 2× upsampling is a resolution workaround and doubles the extractor cost.
- The 32-channel PCA discards 25% of the in-box feature variance; more channels were not tried.
- The AE "projection" is not an orthogonal projection, so the residual is not guaranteed orthogonal to the model manifold, and the zero-correction fixed point need not coincide with an AE least-squares optimum.
- 3 seeds per arm; differences smaller than the seed range (for example PCA vs AE on the wide starts) are not conclusive.
- **Code** (LVPCA folder): feat_aam.py (extractor, appearance models, fitters, training CLI), run_feat_sweep.py (CNN arms), run_feat_linear.py (linear arms), feat_eval.py (--pattern to evaluate a subset), make_feat_figures.py, make_feat_report.py. Data: feat_eval.csv (feature arms), feat_eval_vs_pixel.csv (comparison table).
"""
    open(os.path.join(OUT, "feat_report.md"), "w", encoding="utf-8").write(md)
    print("wrote feat_report.md")


if __name__ == "__main__":
    main()
