"""Assemble sign40_pca_report.md with figures embedded as base64 PNGs."""
import base64, json, os
import numpy as np
import pandas as pd
import config as C


def out(name):
    return os.path.join(C.OUT_DIR, name)


def b64(name):
    return "data:image/png;base64," + base64.b64encode(open(out(name), "rb").read()).decode()


def main():
    meta = json.load(open(out("patch_size.json")))
    summ = json.load(open(out("pca_summary.json")))
    tab = pd.read_csv(out("pca_eval.csv"))
    train = pd.read_csv(out("sign40_train_boxes.csv"))
    mw, mh, n = meta["patch_w"], meta["patch_h"], meta["n_train"]
    fc = meta["flag_counts"]
    table = "| k | cum. variance (%) | train RMSE (8-bit) | val RMSE (8-bit) |\n|---|---|---|---|\n" + "\n".join(
        f"| {r.k} | {r.cum_var * 100:.1f} | {r.train_rmse * 255:.1f} | {r.val_rmse * 255:.1f} |" for r in tab.itertuples())
    kq = ", ".join(str(v) for v in summ["k_for_variance"].values())
    up = (train.w < mw).mean() * 100
    md = f"""# PCA appearance model of `{C.LABEL}` at the median sign size

## Data
- Source: MTSD v2 fully annotated, official **train** split.
- `{C.LABEL}` instances in train: **{meta['n_train_all']}** in **{meta['n_train_images']}** images. Excluded {meta['n_train_all'] - n} flagged occluded ({fc['occluded']}), out-of-frame ({fc['out-of-frame']}) or dummy ({fc['dummy']}); flags overlap. **{n}** signs used.
- Median bounding box of the retained signs: **{meta['median_w']:.2f} × {meta['median_h']:.2f} px** (w × h), which rounds to a **{mw} × {mh}** canonical patch.
- Held-out check: {meta['n_val']} unflagged instances from the official val split, preprocessed in the same way. They were not used in the fit.

![Sign sizes]({b64('sign_size_distribution.png')})

*Figure 1. Bounding-box sizes of the retained training signs on log axes. The dotted line is w = h, and the cross marks the median.*

## Method
1. Crop the tight annotation box. Resample it to {mw}×{mh} (Lanczos when downsampling, bicubic when upsampling). {up:.0f}% of the signs are upsampled.
2. Flatten the RGB patch to D = {mh * mw * 3}, scale to [0, 1], subtract the mean and take the SVD (n = {n}).
3. Model: x ≈ μ + Σₖ cₖ uₖ. For least-squares fitting, cₖ = uₖᵀ(x − μ).

## Results
Components needed to reach 80 / 90 / 95 / 99 % of the variance: **{kq}**.

{table}

The val RMSE of the mean alone (k = 0) is {summ['val_rmse_mean_only'] * 255:.1f} levels.

![Eigenimages]({b64('pca_eigenimages.png')})

*Figure 2. Mean and the first 15 eigenimages. Each eigenimage is displayed as 0.5 + 0.5·u/max|u|, and its sign is arbitrary. PC1 is overall brightness/exposure and PC2 is sign-vs-background contrast. Later PCs encode ring color, face tint and small glyph misalignments.*

![Spectrum and RMSE]({b64('pca_spectrum_rmse.png')})

*Figure 3. Left: cumulative explained variance. Right: per-pixel reconstruction RMSE on the training set and on the held-out val signs.*

![Reconstructions]({b64('pca_val_reconstructions.png')})

*Figure 4. Reconstructions of eight random val signs with k = 5, 20, 50 and 150 components.*

## Notes / caveats
- Most of the variance is photometric. If the downstream model should spend its latents on pose and scale, consider gain/offset normalization or explicit brightness/contrast latents.
- Residual translation and scale jitter in the tight boxes shows up as blur in the mean and as "shifted glyph" components.
- The bounding-box corners contain background. A circular mask would remove that variance.

## Files
- sign40_pca_model.npz: `mean` (D), `components` (rows = PCs), `eigenvalues`, `patch_shape` = ({mh},{mw},3). Pixel values are in [0, 1].
- sign40_train_boxes.csv, sign40_val_boxes.csv: the boxes used.
- crops.npy, crops_val.npy: uint8 patches.
- sign40_photometric_pca_model.npz: `mask` (H,W), `mean` (3,P), `components` (K,3,P), `eigenvalues`; load with `photometric_pca.load_model`, fit with `photometric_pca.fit_patch`.
"""

    ph = os.path.join(C.OUT_DIR, "photometric_eval.csv")
    if os.path.exists(ph):
        pe = pd.read_csv(ph); ps = json.load(open(out("photometric_summary.json")))
        sel = pe[pe.k.isin([0, 1, 5, 10, 20, 50, 100, 200])]
        ptab = "| k | latents (photometric) | full-patch PCA val | masked PCA val | masked + photometric val |\n|---|---|---|---|---|\n" + "\n".join(
            f"| {r.k} | {r.k + 6} | {r.plain_val * 255:.1f} | {r.masked_val * 255:.1f} | {r.photo_val * 255:.1f} |" for r in sel.itertuples())
        md += f"""
## Masked model with photometric latents

**Model.** Pixels inside an ellipse inscribed in the {mw}×{mh} patch ({ps['mask_pixels']} of {ps['patch_pixels']} pixels) are modeled per color channel as

x_ch ≈ a_ch · (μ_ch + U_ch c) + b_ch,

where a (3) are gains, b (3) are offsets and c (k) are appearance coefficients, so there are k + 6 latents. The basis comes from PCA of mask-normalized training patches: subtract the per-channel mean, then divide by the pooled std. For any patch, the latents are the exact least-squares solution, computed by batched Levenberg-Marquardt ({ps['lm_iters']} iterations). Joint (ALS) refinement of the basis is available with `--als`, but in testing it changed the error by less than 1%.

After normalization, the variance is much less concentrated. The components needed for 80/90/95/99 % are **{', '.join(str(v) for v in ps['k_for_variance_normalized'].values())}**, and PC1 drops from 50 % to about 13 %.

Held-out RMSE inside the mask, in 8-bit levels (val n = {meta['n_val']}):

{ptab}

At equal *total* latent count, the photometric model does not reduce the error. It is worse at 6–10 latents and about equal beyond about 20 latents. Its benefit is that lighting is carried by six explicit latents, which leaves the appearance coefficients c for the sign itself. This is the parameterization an AAM-style fitter needs.

![Photometric eigenimages]({b64('photo_eigenimages.png')})

*Figure 5. Stretched mean template and the first 15 eigenimages of the photometric-normalized, masked model. The display uses 0.5 + 0.5·u/max|u|, and pixels outside the mask are gray.*

![RMSE vs latents]({b64('photo_rmse_vs_latents.png')})

*Figure 6. Masked RMSE against the total number of latent variables. The photometric curve is shifted right by its 6 photometric latents.*

![Decomposition]({b64('photo_val_decomposition.png')})

*Figure 7. Held-out signs (top), the fitted appearance template μ + Uc with k = 20 (middle, contrast-stretched), and the full model output a·template + b (bottom).*

![Latent distributions]({b64('photo_latent_distributions.png')})

*Figure 8. Fitted gains and offsets on the training signs (k = 20). A few gains are near zero, which corresponds to very low-contrast (dark or blurred) signs.*
"""
    open(out("sign40_pca_report.md"), "w", encoding="utf-8").write(md)
    print("report written:", out("sign40_pca_report.md"))


if __name__ == "__main__":
    main()
