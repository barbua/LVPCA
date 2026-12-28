"""Figures for the masked photometric PCA model."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import config as C
import make_figures  # noqa: F401  (shared rcParams)
from photometric_pca import load_model, to_masked, to_image, reconstruct, template

BLUE, RED, GREY, ORANGE = "#1f4e79", "#c0504d", "#7f7f7f", "#d08b2c"
int_fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}")


def out(name):
    return os.path.join(C.OUT_DIR, name)


def stretch(v, mask):
    """Min-max a (3,P) template into [0,1] for display."""
    lo, hi = v.min(), v.max()
    return to_image((v - lo) / (hi - lo + 1e-12), mask)


def main():
    mask, mu, U, ev = load_model()
    Xva = np.load(out("crops_val.npy")).astype(np.float64) / 255
    Yva = to_masked(Xva, mask)
    ev_tab = pd.read_csv(out("photometric_eval.csv"))

    # 1. mean template + first 15 photometric-normalized eigenimages
    fig, axs = plt.subplots(2, 8, figsize=(7.2, 2.2))
    for j, ax in enumerate(axs.flat):
        if j == 0:
            ax.imshow(stretch(mu, mask)); ax.set_title("mean (stretched)")
        else:
            u = U[:, :, j - 1]
            ax.imshow(to_image(np.clip(0.5 + 0.5 * u / np.abs(u).max(), 0, 1), mask)); ax.set_title(f"PC{j} ({ev[j - 1] / ev.sum() * 100:.1f}%)")
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out("photo_eigenimages.png")); plt.close(fig)

    # 2. masked RMSE vs total latent count (val solid, train dashed)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    series = [("plain_", 0, GREY, "PCA, full patch (k latents)"),
              ("masked_", 0, BLUE, "PCA, masked (k latents)"),
              ("photo_", 6, RED, "masked + photometric (k + 6 latents)")]
    for pre, extra, col, lab in series:
        L = ev_tab.k + extra
        sel = L > 0
        ax.plot(L[sel], ev_tab[pre + "val"][sel] * 255, "-o", ms=2.5, color=col, label=lab)
        ax.plot(L[sel], ev_tab[pre + "train"][sel] * 255, "--", lw=0.8, color=col)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(int_fmt)
    ax.set_xlabel("total number of latent variables"); ax.set_ylabel("RMSE inside mask (8-bit levels)")
    ax.set_title("At equal latent count, photometric latents do not lower the error", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.03, "solid: held-out val (n=%d)   dashed: train" % len(Yva), transform=ax.transAxes, fontsize=6, color="#444")
    fig.tight_layout(); fig.savefig(out("photo_rmse_vs_latents.png")); plt.close(fig)

    # 3. decomposition of held-out reconstructions (k = 20)
    k = 20
    sel = np.random.default_rng(1).choice(len(Yva), 8, replace=False)
    R, (a, b, c) = reconstruct(Yva[sel], mu, U[:, :, :k])
    T = template(mu, U[:, :, :k], c)
    fig, axs = plt.subplots(3, 8, figsize=(6.0, 2.7))
    for j in range(8):
        axs[0, j].imshow(to_image(Yva[sel[j]], mask))
        axs[1, j].imshow(stretch(T[j], mask))
        axs[2, j].imshow(np.clip(to_image(R[j], mask), 0, 1))
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for r, lab in enumerate(["original", "template\nμ+Uc", "a·template+b"]):
        axs[r, 0].set_ylabel(lab)
    fig.suptitle(f"Held-out signs: appearance (k={k}) separated from photometric latents", x=0.02, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(out("photo_val_decomposition.png")); plt.close(fig)

    # 4. distribution of fitted photometric latents on the training set (k = 20)
    lat = np.load(out("photometric_latents_train_k20.npz"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.4))
    for ch, (name, col, ls) in enumerate([("R", RED, "-"), ("G", ORANGE, "--"), ("B", BLUE, ":")]):
        a1.hist(lat["gain"][:, ch], bins=40, histtype="step", color=col, ls=ls, lw=1.2, label=name)
        a2.hist(lat["offset"][:, ch] * 255, bins=40, histtype="step", color=col, ls=ls, lw=1.2, label=name)
    a1.set_xlabel("gain a (relative to template)"); a1.set_ylabel("training signs")
    a2.set_xlabel("offset b (8-bit levels)")
    a1.set_title("Fitted gains span about 10x across signs", loc="left"); a2.set_title("Offsets track mean brightness", loc="left")
    a1.legend(frameon=False, title="channel", title_fontsize=6)
    fig.tight_layout(); fig.savefig(out("photo_latent_distributions.png")); plt.close(fig)
    print("photometric figures written")


if __name__ == "__main__":
    main()
