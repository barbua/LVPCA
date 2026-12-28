"""Figures: size distribution, eigenimages, spectrum + RMSE, val reconstructions."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import config as C
from fit_pca import load_model, load_patches, rmse

BLUE, RED = "#1f4e79", "#c0504d"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
int_fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}")


def out(name):
    return os.path.join(C.OUT_DIR, name)


def main():
    mu, Vt, ev, (mh, mw, _) = load_model()
    cev = np.cumsum(ev) / ev.sum()
    A, Av = load_patches("crops.npy"), load_patches("crops_val.npy")
    train = pd.read_csv(out("sign40_train_boxes.csv"))
    img = lambda v: v.reshape(mh, mw, 3)
    pc_img = lambda v: np.clip(0.5 + 0.5 * v / np.abs(v).max(), 0, 1).reshape(mh, mw, 3)

    # 1. size distribution
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(train.w, train.h, s=4, alpha=0.4, color=BLUE, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.plot([10, 500], [10, 500], color="#aaa", lw=0.6, ls=":")
    ax.scatter([train.w.median()], [train.h.median()], marker="+", s=80, color=RED, lw=1.5,
               label=f"median {train.w.median():.1f}×{train.h.median():.1f} px")
    ax.xaxis.set_major_formatter(int_fmt); ax.yaxis.set_major_formatter(int_fmt)
    ax.set_xlabel("box width (px)"); ax.set_ylabel("box height (px)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Training sign sizes (n={len(train)})", loc="left")
    fig.tight_layout(); fig.savefig(out("sign_size_distribution.png")); plt.close(fig)

    # 2. mean + first 15 eigenimages (sign of each PC is arbitrary)
    fig, axs = plt.subplots(2, 8, figsize=(7.2, 2.2))
    for j, ax in enumerate(axs.flat):
        if j == 0:
            ax.imshow(np.clip(img(mu), 0, 1)); ax.set_title("mean")
        else:
            ax.imshow(pc_img(Vt[j - 1])); ax.set_title(f"PC{j} ({ev[j - 1] / ev.sum() * 100:.1f}%)")
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out("pca_eigenimages.png")); plt.close(fig)

    # 3. cumulative variance + train/val RMSE
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a1.plot(np.arange(1, len(cev) + 1), cev * 100, color=BLUE); a1.set_xscale("log")
    for t in (0.9, 0.95):
        k = int(np.searchsorted(cev, t) + 1)
        a1.axhline(t * 100, ls=":", color="#888", lw=0.8)
        a1.annotate(f"{int(t * 100)}% at k={k}", (k, t * 100), xytext=(4, -10), textcoords="offset points", fontsize=7)
    a1.set_xlabel("number of components k"); a1.set_ylabel("cumulative variance explained (%)")
    a1.set_title("Variance is spread over many components", loc="left"); a1.xaxis.set_major_formatter(int_fmt)
    K = np.unique(np.round(np.logspace(0, np.log10(400), 25)).astype(int))
    a2.plot(K, [rmse(A, mu, Vt, k) * 255 for k in K], "-o", ms=2.5, color=BLUE, label=f"train (n={len(A)})")
    a2.plot(K, [rmse(Av, mu, Vt, k) * 255 for k in K], "-s", ms=2.5, color=RED, label=f"held-out val (n={len(Av)})")
    a2.set_xscale("log"); a2.xaxis.set_major_formatter(int_fmt)
    a2.set_xlabel("number of components k"); a2.set_ylabel("reconstruction RMSE (8-bit levels)")
    a2.set_title("Held-out error separates from train beyond ~20 PCs", loc="left"); a2.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out("pca_spectrum_rmse.png")); plt.close(fig)

    # 4. reconstructions of random val signs
    sel = np.random.default_rng(1).choice(len(Av), 8, replace=False)
    kr = [5, 20, 50, 150]
    fig, axs = plt.subplots(len(kr) + 1, 8, figsize=(6.0, 4.2))
    for c, i in enumerate(sel):
        axs[0, c].imshow(img(Av[i]))
        for r, k in enumerate(kr):
            R = ((Av[i] - mu) @ Vt[:k].T) @ Vt[:k] + mu
            axs[r + 1, c].imshow(np.clip(img(R), 0, 1))
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0, 0].set_ylabel("original")
    for r, k in enumerate(kr):
        axs[r + 1, 0].set_ylabel(f"k={k}")
    fig.suptitle("Reconstructions of held-out validation signs", x=0.02, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(out("pca_val_reconstructions.png")); plt.close(fig)
    print("figures written to", C.OUT_DIR)


if __name__ == "__main__":
    main()
