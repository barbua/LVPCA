"""Assemble outputs/aam_report.md (figures embedded as base64) from aam_eval.csv and the run logs."""
import base64, os
import numpy as np
import pandas as pd
import torch
from aam_model import OUT
from make_aam_figures import ARMS, ARMS_V2, SEEDS

def b64(name):
    return "data:image/png;base64," + base64.b64encode(open(os.path.join(OUT, name), "rb").read()).decode()


def arm_table(df, cond, step, cols):
    lines = []
    ls = df[(df.method == "ls_reference") & (df.cond == cond)]
    for key, lab, _, _ in ARMS:
        rs = [df[(df.method == key.format(s)) & (df.cond == cond) & (df.step == step)] for s in SEEDS]
        rs = [r.iloc[0] for r in rs if len(r)]
        if not rs:
            continue
        cells = []
        for c, fmt in cols:
            v = np.array([r[c] for r in rs], dtype=float)
            if np.all(np.isnan(v)):
                cells.append("—"); continue
            cells.append(f"{v.mean():{fmt}} [{v.min():{fmt}}–{v.max():{fmt}}]" if len(v) > 1 else f"{v[0]:{fmt}}")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    if len(ls):
        r = ls.iloc[0]
        lines.append("| direct LS (LM, 4-level coarse-to-fine, 240 its) | " +
                     " | ".join(f"{r[c]:{fmt}}" if c in r and pd.notna(r[c]) else "—" for c, fmt in cols) + " |")
    return lines


def v2_section():
    dfa = pd.read_csv(os.path.join(OUT, "aam_eval_all.csv"))
    def vals(key, cond, step, col):
        v = [dfa[(dfa.method == key.format(s_)) & (dfa.cond == cond) & (dfa.step == step)][col].values for s_ in SEEDS]
        return np.array([x[0] for x in v if len(x)], dtype=float)
    def cell(key, cond, step, col, f=".3f"):
        v = vals(key, cond, step, col)
        if not len(v) or np.all(np.isnan(v)):
            return "—"
        return f"{v.mean():{f}} [{v.min():{f}}–{v.max():{f}}]"
    proj = lambda key: "_proj" in key
    rows = []
    for key, lab, *_ in ARMS_V2:
        if not len(vals(key, "dist_train", 10, "succ")):
            continue
        rho = cell(key, "dist_train", 100, "rho_median", ".2f") if proj(key) and "search" not in key else "—"
        frac = cell(key, "dist_train", 100, "frac_rho_lt1", ".2f") if proj(key) and "search" not in key else "—"
        rows.append(f"| {lab} | {cell(key, 'dist_train', 10, 'succ')} | {cell(key, 'dist_train', 100, 'succ')} | "
                    f"{cell(key, 'dist_train', 100, 'iou_ann')} | {cell(key, 'dist_train', 100, 'center_err')} | "
                    f"{cell(key, 'dist_train', 100, 'rmse', '.1f')} | {cell(key, 'dist_train', 100, 'dnorm_pose', '.4f')} | "
                    f"{cell(key, 'dist_train', 100, 'drift_10_100')} | {rho} | {frac} |")
    wide = []
    for key, lab, *_ in ARMS_V2:
        if not len(vals(key, "dist_wide", 10, "succ")):
            continue
        wide.append(f"| {lab} | {cell(key, 'dist_wide', 10, 'succ')} | {cell(key, 'dist_wide', 100, 'succ')} | {cell(key, 'dist_wide', 100, 'iou')} |")
    lsr = dfa[(dfa.method == "ls_reference") & (dfa.cond == "dist_train")].iloc[0]
    lsw = dfa[(dfa.method == "ls_reference") & (dfa.cond == "dist_wide")].iloc[0]
    m = lambda key, cond, step, col: vals(key, cond, step, col).mean()
    trs = pd.read_csv(os.path.join(OUT, "aam_training_summary.csv")).set_index("run")
    nterms = lambda key: " / ".join(f"{trs.loc[key.format(s_), 'neumann_terms']:.1f}" for s_ in SEEDS)
    head = ("| arm | success, step 10 | success, step 100 | IoU vs annotation, step 100 | median center err, step 100 | "
            "median masked RMSE (8-bit), step 100 | mean ‖pose correction‖, step 100 | pose drift 10→100 | median ρ(J_pose) | fraction ρ < 1 |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    md = f"""## Update: appearance by projection, and C-RBP initialized from BPTT

**Change.** In "projected" arms the appearance coefficients are no longer state variables predicted by the regressor.
At every iteration c is estimated by PCA projection of the normalized sample,
c* = argmin ‖N(s(p)) − μ − Uc‖² + ‖c/σ‖² (the same ridge as the LS energy), and the gain/offset by closed-form
least squares given c. The regressor sees the projected residual N(s) − μ − Uc* and predicts **pose corrections only**.
This is the project-out formulation of AAM fitting. The dynamics then live on the 4 pose coordinates, so the
fixed-point condition (zero pose correction) and the Jacobian/stability analysis involve only the pose.

**C-RBP initialized from BPTT.** The CNN C-RBP arms start from the same-seed BPTT checkpoint (same appearance mode) and are fine-tuned for 1,500 steps at lr 3e-5 with the Lipschitz penalty.

**Optimization note.** Projected CNN arms diverged at the original lr 1e-3 / gradient clip 10, so they use lr 1e-4, clip 1.0 and a 200-step warmup. A control arm trains the original predicted-appearance BPTT CNN with these same settings ("lr 1e-4"), to separate the effect of projection from that of the optimizer.

**Results on held-out test signs** (training-distribution starts, 116 signs × 8; mean [min–max] over 3 seeds; checkpoints selected at step 10 on the inner validation split). ρ(J_pose) is the spectral radius of the pose-to-pose one-step Jacobian at the step-100 state, reported for projected arms, where it is the whole Jacobian. Direct LS (240 LM iterations) reaches success {lsr.succ:.3f}.

{head}
""" + "\n".join(rows) + f"""

**Wider starts** (±0.5 box sizes, ±40% scale, ±15% aspect; direct LS success {lsw.succ:.3f}):

| arm | success, step 10 | success, step 100 | IoU vs LS target, step 100 |
|---|---|---|---|
""" + "\n".join(wide) + f"""

![v2 summary]({b64('aam_v2_summary_dist_train.png')})

*Figure U1. Success at step 10 (open circles) and step 100 (filled) for each arm; one dot per seed, tick = mean. The dash-dot line marks direct LS.*

![v2 iterations]({b64('aam_v2_iterations.png')})

*Figure U2. Mean IoU and mean pose-correction norm over 100 iterations (solid = projected appearance, dashed/dotted = predicted appearance).*

![v2 sequences]({b64('aam_v2_sequences.png')})

*Figure U3. The same four perturbed test starts fitted by the BPTT CNN with predicted appearance (top four rows) and with projected appearance (bottom four rows).*

**Findings from the update**
1. **Projection removes the drift.** BPTT-CNN with projected appearance reaches success {m('bptt_cnn_ls_s{}_proj','dist_train',10,'succ'):.3f} at step 10 and keeps {m('bptt_cnn_ls_s{}_proj','dist_train',100,'succ'):.3f} at step 100, with a pose correction of {m('bptt_cnn_ls_s{}_proj','dist_train',100,'dnorm_pose'):.4f} and pose drift {m('bptt_cnn_ls_s{}_proj','dist_train',100,'drift_10_100'):.3f} box sizes between steps 10 and 100. With predicted appearance and the same optimizer, success falls from {m('bptt_cnn_ls_s{}_lr1e-4','dist_train',10,'succ'):.3f} to {m('bptt_cnn_ls_s{}_lr1e-4','dist_train',100,'succ'):.3f}; with the original optimizer it falls from {m('bptt_cnn_ls_s{}','dist_train',10,'succ'):.3f} to {m('bptt_cnn_ls_s{}','dist_train',100,'succ'):.3f}. The stability comes from projecting the appearance, not from the learning rate.
2. **The projected BPTT fit is close to the least-squares solution.** At step 100 its median masked RMSE is {m('bptt_cnn_ls_s{}_proj','dist_train',100,'rmse'):.1f} levels (direct LS: {lsr.rmse:.1f}), against {m('bptt_cnn_ls_s{}','dist_train',100,'rmse'):.1f} for the predicted-appearance BPTT CNN. Its success at step 10 also exceeds direct LS ({lsr.succ:.3f}) from the same starts.
3. **C-RBP initialized from BPTT works only with projected appearance.** In projected mode it gives the most strictly convergent dynamics: success {m('crbp_cnn_ls_s{}_proj_ftbptt','dist_train',10,'succ'):.3f} at step 10 and {m('crbp_cnn_ls_s{}_proj_ftbptt','dist_train',100,'succ'):.3f} at step 100, pose correction {m('crbp_cnn_ls_s{}_proj_ftbptt','dist_train',100,'dnorm_pose'):.4f} at step 100, and ρ(J_pose) < 1 for {m('crbp_cnn_ls_s{}_proj_ftbptt','dist_train',100,'frac_rho_lt1'):.2f} of end states (BPTT projected: {m('bptt_cnn_ls_s{}_proj','dist_train',100,'frac_rho_lt1'):.2f}). It trades a few points of success for that convergence. With predicted appearance, fine-tuning from BPTT degrades the model (success {m('crbp_cnn_ls_s{}_ftbptt','dist_train',10,'succ'):.3f} → {m('crbp_cnn_ls_s{}_ftbptt','dist_train',100,'succ'):.3f}), because the 30-dimensional map is far from contractive at initialization and the penalty pulls it away from the BPTT solution.
4. **Plain RBP becomes usable once the dynamics are pose-only.** Projected RBP-CNN reaches {m('rbp_cnn_ls_s{}_proj','dist_train',100,'succ'):.3f} at step 100 (predicted-appearance RBP: {m('rbp_cnn_ls_s{}','dist_train',100,'succ'):.3f}). Without the Lipschitz penalty, however, its Neumann series still often hits the divergence guard: it averages {nterms('rbp_cnn_ls_s{}_proj')} of 20 terms by seed, against {nterms('crbp_cnn_ls_s{}_proj')} for projected C-RBP. It also converges slowly: success at step 10 is only {m('rbp_cnn_ls_s{}_proj','dist_train',10,'succ'):.3f}.
5. **Linear regressors stay weak even with projection.** The classic AAM with step search improves from {m('classic_linear_ls_s{}_search','dist_train',10,'succ'):.3f} to {m('classic_linear_ls_s{}_proj_search','dist_train',10,'succ'):.3f} with projected appearance, but linear BPTT still drifts.
6. **Selection at step 100 changes nothing material.** For the fine-tuned and projected-BPTT arms, the checkpoints selected for best validation IoU at step 100 perform within ±0.01 of the step-10-selected ones on test (rows with suffix "sel100" in aam_eval_all.csv).

"""
    return md


def main():
    df = pd.read_csv(os.path.join(OUT, "aam_eval.csv"))
    tr = pd.read_csv(os.path.join(OUT, "aam_training_summary.csv"))
    T = torch.load(os.path.join(OUT, "aam_targets.pt"))
    n_test = len(T["test"]["ls"])
    cols_main = [("iou", ".3f"), ("succ", ".3f"), ("iou_ann", ".3f"), ("center_err", ".3f"), ("scale_err", ".3f"), ("rmse", ".1f")]
    cols_dyn = [("dnorm", ".3f"), ("drift_10_100", ".3f"), ("rho_median", ".2f"), ("frac_rho_lt1", ".2f")]
    head_main = "| method | IoU vs LS target | success (IoU ≥ 0.8) | IoU vs annotation | median center err (box sizes) | median scale err (log) | median masked RMSE (8-bit) |\n|---|---|---|---|---|---|---|"
    head_dyn = "| method | mean ‖Δh‖ at step 100 | mean pose drift step 10→100 | median spectral radius ρ(J) at step 100 | fraction ρ < 1 |\n|---|---|---|---|---|"
    t10 = "\n".join(arm_table(df, "dist_train", 10, cols_main))
    t100 = "\n".join(arm_table(df, "dist_train", 100, cols_main))
    tw = "\n".join(arm_table(df, "dist_wide", 100, cols_main))
    tdyn = "\n".join(l for l in arm_table(df, "dist_train", 100, cols_dyn) if "direct LS" not in l)
    def cost(m, r):
        x = tr[tr.run.str.startswith(f"{m}_{r}_")]
        if not len(x):
            return "—"
        out = f"{x.sec_per_step.mean():.2f} s/step, {x.peak_mem_mb.mean():.0f} MB"
        return out + (f", Neumann terms used {x.neumann_terms.mean():.1f}/20" if m != "bptt" else "")
    def fp_final(m, r):
        v = [torch.load(os.path.join(OUT, "aam_runs", f"{m}_{r}_ls_s{s_}.pt"))["history"][-1]["fp"] for s_ in SEEDS]
        return f"{np.mean(v):.4f}"
    fp = pd.read_csv(os.path.join(OUT, "aam_fixedpoint_analysis.csv"))
    fp_tab = "| method | seed | ‖Δ pose‖ step 10 → 100 | ‖Δ appearance‖ step 10 → 100 | ‖Δ gain‖ step 10 → 100 | median ρ (full) | median ρ (pose block) | fraction ρ_pose < 1 |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| CNN, {'BPTT' if r.method == 'bptt' else 'C-RBP'} | {r.seed} | {r['d_pose@10']:.3f} → {r['d_pose@100']:.3f} | {r['d_appearance@10']:.3f} → {r['d_appearance@100']:.3f} | "
        f"{r['d_gain@10']:.3f} → {r['d_gain@100']:.3f} | {r.rho_full_median:.3f} | {r.rho_pose_median:.3f} | {r.frac_rho_pose_lt1:.2f} |" for _, r in fp.iterrows())
    def val(key, cond, step, col):
        v = [df[(df.method == key.format(s_)) & (df.cond == cond) & (df.step == step)][col].values for s_ in SEEDS]
        v = np.array([x[0] for x in v if len(x)]); return v.mean(), v.min(), v.max()
    def fmt3(t): return f"{t[0]:.3f} (seeds {t[1]:.3f}–{t[2]:.3f})"
    lsr = df[(df.method == "ls_reference") & (df.cond == "dist_train")].iloc[0]
    lsw = df[(df.method == "ls_reference") & (df.cond == "dist_wide")].iloc[0]
    findings = f"""## Key findings
1. **A CNN regressor trained with BPTT is the best fitter at its training horizon.** After 10 iterations from training-distribution starts, its success rate is {fmt3(val('bptt_cnn_ls_s{}', 'dist_train', 10, 'succ'))}. The comparison values are {lsr.succ:.3f} for direct coarse-to-fine least squares (240 LM iterations) and {fmt3(val('classic_linear_ls_s{}_search', 'dist_train', 10, 'succ'))} for the classic AAM with step search. When direct LS does converge it is more precise: median center error {lsr.center_err:.3f} vs {val('bptt_cnn_ls_s{}', 'dist_train', 10, 'center_err')[0]:.3f} box sizes, and median masked RMSE {lsr.rmse:.1f} vs {val('bptt_cnn_ls_s{}', 'dist_train', 10, 'rmse')[0]:.1f} levels. From wider starts (±0.5 box sizes, ±40% scale), BPTT-CNN reaches {fmt3(val('bptt_cnn_ls_s{}', 'dist_wide', 10, 'succ'))} at step 10, against {lsw.succ:.3f} for direct LS.
2. **BPTT's dynamics do not stop at the solution.** By step 100, BPTT-CNN success falls to {fmt3(val('bptt_cnn_ls_s{}', 'dist_train', 100, 'succ'))}. Its mean predicted correction grows from {val('bptt_cnn_ls_s{}', 'dist_train', 10, 'dnorm')[0]:.3f} at step 10 to {val('bptt_cnn_ls_s{}', 'dist_train', 100, 'dnorm')[0]:.3f} at step 100. The drift starts in the appearance and photometric latents and then pulls the pose away (table below). This is the pathology Linsley et al. (2020) describe for BPTT-trained recurrent CNNs.
3. **C-RBP gives dynamics whose predicted correction keeps shrinking, but it fits worse at short horizons.** CNN C-RBP improves from success {fmt3(val('crbp_cnn_ls_s{}', 'dist_train', 10, 'succ'))} at step 10 to {fmt3(val('crbp_cnn_ls_s{}', 'dist_train', 100, 'succ'))} at step 100. Its mean correction is {val('crbp_cnn_ls_s{}', 'dist_train', 100, 'dnorm')[0]:.3f} at step 100, and its mean IoU at step 100 is {fmt3(val('crbp_cnn_ls_s{}', 'dist_train', 100, 'iou'))}, against {fmt3(val('bptt_cnn_ls_s{}', 'dist_train', 100, 'iou'))} for BPTT. The stabilization is not uniform: one of three seeds (seed 2) still has a locally expanding pose block at most end states.
4. **Plain RBP fails.** The learned map is not contractive, so the Neumann series for (I − J)⁻¹ diverges. Without a truncation guard the gradients become infinite. With the guard, CNN-RBP success at step 10 is {fmt3(val('rbp_cnn_ls_s{}', 'dist_train', 10, 'succ'))}.
5. **The linear regressor is the bottleneck for every linear arm.** Fine-tuning the classic AAM solution with BPTT, RBP or C-RBP does not beat the classic step-search fitter. As a pure dynamical system (no step search), the classic regressor peaks after about 3 steps and then drifts.
6. **The zero-delta-at-convergence requirement is met only approximately.** The fixed-point term ‖R(r(h_target))‖²_W at the end of training is {fp_final('bptt', 'cnn')} for CNN-BPTT and {fp_final('crbp', 'cnn')} for CNN-C-RBP (mean over seeds), so the predicted correction at the LS target is small. Along actual trajectories, the correction decays toward zero only for the contractive (C-RBP seeds 0–1) dynamics. The full Jacobian's spectral radius is about 1 for all learned models, because some latent directions are left uncorrected (neutral eigenvalues), so the pose block is the meaningful stability measure.
"""
    ls_tgt = {sp: float(__import__('aam_model').box_iou(T[sp]['ls'][:, :4], T[sp]['gt'][:, :4]).mean()) for sp in T}
    md = f"""# Recurrent AAM fitting of the speed-limit-40 sign: BPTT vs (C-)RBP

The study has two rounds. The update section comes first, because its projected-appearance arms supersede the first-round conclusions about drift.


{v2_section()}
---
# First round (appearance predicted by the regressor)

## Goal
Learn a dynamical system h_(t+1) = F(h_t) that fits the masked photometric PCA model of the
`regulatory--maximum-speed-limit-40--g1` sign to an image in a least-squares sense. A regressor maps the
current residual to a correction of the position, scale, photometric and appearance latents, and the
predicted correction should be zero at convergence. This follows Cootes, Edwards & Taylor (1998; AAM), trained end to end
with back-propagation through time or recurrent back-propagation (Liao et al., 2018; Linsley et al., 2020).

## Model
- **Data.** Each sign is cut from its full MTSD image as a 160×160 context crop. The crop is resampled so the sign is about 49.5 px wide (about 3.2× context). Train signs are split by image into fit (750 signs) and validation (77) sets; the 116 MTSD-val signs are the held-out test set. These files are written by extract_context.py.
- **State** h ∈ R^30: box center (cx, cy), log width/height, per-channel log-gain (3), offset (3), and 20 appearance coefficients.
- **Model image** inside the elliptical mask: a·(μ + Uc) + b. The sample s(p) comes from bilinear warping of the crop by the box.
- **Regressor input:** r = (s − a·(μ+Uc) − b) / std(s), the image-space residual scaled by sample contrast. **Output:** a dimensionless correction d in the patch frame. The center moves by w·d₀ (and h·d₁ vertically); log-size, log-gain, offset (in units of the pooled gain) and appearance (in units of σ_c) move by the remaining components of d. Steps pass through a soft trust region d ← m·tanh(d/m), which is the identity near a fixed point.
- **Regressors:** linear (A·r + b₀, 5784 → 30) and a 4-layer CNN with a 2-layer MLP head.
- **Target.** The least-squares optimum of the classic AAM energy ‖N(s(p)) − μ − Uc‖² + ‖c/σ‖², where N removes the per-channel mean and divides by the pooled std, reached by Levenberg-Marquardt from the annotated box. Its gain and offset are solved in closed form. Mean IoU between the LS target and the annotation is {ls_tgt['fit']:.3f} (fit) / {ls_tgt['val']:.3f} (val) / {ls_tgt['test']:.3f} (test). This mismatch reflects box-annotation noise plus the residual bias of the LS objective.
- **Loss:** a weighted squared state error over the trajectory (BPTT) or at the fixed point (RBP), plus a fixed-point term ‖R(r(h_target))‖², which asks for zero predicted correction at the solution. C-RBP adds the Lipschitz-coefficient penalty ‖(1ᵀJ − 0.9)₊‖² × 10 at h*, with J the Jacobian of the dimensionless one-step map.

## What the least-squares objective itself does

![Energy landscape]({b64('aam_energy_landscape.png')})

*Figure 1. Profile energy (latents optimized at each pose) against offsets from the annotated box, on the test signs. The basin is only about ±0.15 box sizes wide; beyond about 0.2 the energy plateaus, so gradient-based LS fitting from ±0.3 starts often stalls. With free gain and offset, the image-space energy has degenerate minima: in LM fits, more than 25% of boxes collapse onto flat regions. The normalized-frame energy with a free gain diverges as a → ∞. Only the classic AAM sample normalization gives a usable LS objective.*

![Classic regressor]({b64('aam_classic_prediction.png')})

*Figure 2. Classic AAM ridge regressor (training perturbations ±0.3 box sizes, ±25% scale), analog of Cootes et al. Fig. 7/8. Translation is predicted with the right sign inside the training range but under-estimated, and the sign reverses beyond about ±0.35; scale is hardly predicted.*

## Training

![Training curves]({b64('aam_training_curves.png')})

*Figure 3. Model-selection curves on the inner validation split (mean IoU after 10 steps). The checkpoint with the best validation IoU is kept; the test set is never used for selection. Linear arms start from the classic AAM solution of the same seed.*

Cost per arm, mean over seeds (RTX 5080 laptop, 3 runs in parallel; batch 64):
- CNN, BPTT (T = 10): {cost('bptt', 'cnn')}
- CNN, RBP (forward ≤ 50 steps, K = 20): {cost('rbp', 'cnn')}
- CNN, C-RBP: {cost('crbp', 'cnn')}
- linear, BPTT: {cost('bptt', 'linear')}; linear, RBP: {cost('rbp', 'linear')}; linear, C-RBP: {cost('crbp', 'linear')}

Peak memory for BPTT grows with T, while RBP's does not; at T = 10 and this model size the difference is small. "Neumann terms used" below 20 means the series stopped early: the divergence guard ends the sum once ‖v_k‖ exceeds 10‖g‖, which only happens when F is not contractive at h*.

{findings}
## Results on held-out test signs (n = {n_test})

Starts are drawn from the training perturbation distribution: 8 per sign, translation ±0.3 box sizes, scale ±25%, aspect ±10%, with c = 0 and gain/offset fitted to the mean template. Values are mean [min–max] over 3 seeds; the classic AAM with step search uses the paper's accept-if-energy-decreases rule.

**After 10 iterations (the BPTT training horizon)**

{head_main}
{t10}

**After 100 iterations (10× the BPTT horizon)**

{head_main}
{t100}

**Wider starts (±0.5 box sizes, ±40% scale, ±15% aspect), after 100 iterations**

{head_main}
{tw}

**Fixed-point behavior (training-distribution starts, step 100).** ‖Δh‖ is the norm of the predicted dimensionless correction (zero at a fixed point). ρ(J) is the spectral radius of the one-step map's Jacobian at the final state; ρ < 1 means a locally attracting fixed point.

{head_dyn}
{tdyn}

**Where the drift comes from (CNN regressors, 464 training-distribution starts on test signs).** The columns give block norms of the predicted correction and the spectral radius of the one-step Jacobian at the step-100 state. The full-state radius is about 1 because of neutral latent directions; the pose block is the informative part.

{fp_tab}

![Success vs displacement]({b64('aam_success_vs_displacement.png')})

*Figure 4. Success rate (IoU ≥ 0.8 against the LS target) after 100 iterations, as a function of a pure initial translation (left; 8 directions) or a pure initial scale change (right). Shaded regions mark the training range.*

![Iterations]({b64('aam_iterations.png')})

*Figure 5. Left: mean IoU against iteration (log axis) for training-distribution starts. Right: mean norm of the predicted correction; it decays toward zero only for dynamics that settle into a fixed point.*

![Sequences]({b64('aam_sequences.png')})

*Figure 6. Fitting sequences on four test signs from the same perturbed starts (red: current box; yellow: LS target).*

## Notes and limitations
- **Pose** has only 4 parameters (center, width, height); MTSD boxes carry no rotation. The LS target differs from the annotation by IoU ≈ 0.89 on average, so success against the annotation is bounded well below 1.
- **Deviations from the papers.** (i) The Neumann-RBP sum is truncated when its terms grow; without this guard plain RBP produces infinite gradients within about 20 iterations. (ii) The LCP weight is 10, because λ_LCP = 1 did not stabilize training here. (iii) A soft step limit and state clamping keep the iterated map finite.
- **Seeds.** 3 seeds per arm, paired by seed (the same perturbation streams), with selection on the inner validation split only. Differences smaller than the seed range should not be read as real.
- **Code** (LVPCA folder): extract_context.py, aam_model.py, train_aam.py, run_aam_sweep.py (first round), run_aam_sweep2.py / run_aam_sweep3.py (update), eval_aam.py, make_aam_figures.py, make_aam_report.py. First-round tables come from aam_eval.csv, update tables from aam_eval_all.csv, and training cost from aam_training_summary.csv.
"""
    open(os.path.join(OUT, "aam_report.md"), "w", encoding="utf-8").write(md)
    print("wrote aam_report.md")


if __name__ == "__main__":
    main()
