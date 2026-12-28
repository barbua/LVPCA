"""Figures comparing DINOv3-feature fitters with pixel-space projected fitters."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import make_figures  # noqa: F401
OUT = os.path.join(HERE, "outputs")
BLUE, RED, GREY, GREEN, ORANGE, PURPLE = "#1f4e79", "#c0504d", "#7f7f7f", "#4a8c5c", "#d08b2c", "#8a6bb0"
fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
SEEDS = [0, 1, 2]
ARMS = [("classic_linear_ls_s{}_proj_search", "pixels: classic AAM, step search", GREY, "--", "s"),
        ("bptt_cnn_ls_s{}_proj", "pixels: CNN BPTT", BLUE, "--", "o"),
        ("crbp_cnn_ls_s{}_proj_ftbptt", "pixels: CNN C-RBP from BPTT", GREEN, "--", "^"),
        ("feat_bptt_pca_s{}", "DINOv3 + PCA: CNN BPTT", BLUE, "-", "o"),
        ("feat_crbp_pca_s{}_ftbptt", "DINOv3 + PCA: CNN C-RBP from BPTT", GREEN, "-", "^"),
        ("feat_bptt_ae_s{}", "DINOv3 + conv AE: CNN BPTT", PURPLE, "-", "o"),
        ("feat_crbp_ae_s{}_ftbptt", "DINOv3 + conv AE: CNN C-RBP from BPTT", ORANGE, "-", "^")]


def load():
    df = pd.read_csv(os.path.join(OUT, "feat_eval_vs_pixel.csv"))
    C = dict(np.load(os.path.join(OUT, "aam_eval_curves_v2.npz"))); C.update(dict(np.load(os.path.join(OUT, "feat_eval_curves.npz"))))
    return df, C


def vals(df, key, cond, step, col="succ"):
    out = []
    for s in SEEDS:
        r = df[(df.method == key.format(s)) & (df.cond == cond) & (df.step == step)]
        if len(r):
            out.append(r[col].values[0])
    return np.array(out)


def fig_summary(path=None, arms=None, title=None):
    arms = arms or ARMS
    df, _ = load()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    y = np.arange(len(arms))[::-1]
    for ax, cond, ptitle in zip(axs, ["dist_train", "dist_wide"], ["training-distribution starts", "wide starts (±0.5, ±40%)"]):
        for yi, (key, lab, col, ls, mk) in zip(y, arms):
            for off, step, face in [(-0.17, 10, "white"), (0.17, 100, col)]:
                v = vals(df, key, cond, step)
                if not len(v):
                    continue
                ax.plot([v.min(), v.max()], [yi + off] * 2, color=col, lw=1.0)
                ax.scatter(v, [yi + off] * len(v), s=10, facecolor=face, edgecolor=col, lw=0.8, zorder=3)
                ax.plot([v.mean()] * 2, [yi + off - 0.12, yi + off + 0.12], color=col, lw=2.0)
        lsr = df[(df.method == "ls_reference") & (df.cond == cond)].succ.values[0]
        ax.axvline(lsr, color="#000", lw=0.8, ls="-.")
        ax.set_title(ptitle, loc="left"); ax.set_xlabel("success (IoU ≥ 0.8 vs LS target)"); ax.set_xlim(-0.02, 1.0)
    axs[0].set_yticks(y); axs[0].set_yticklabels([a[1] for a in arms], fontsize=6)
    axs[1].scatter([], [], s=10, facecolor="white", edgecolor="#444", label="step 10"); axs[1].scatter([], [], s=10, facecolor="#444", edgecolor="#444", label="step 100")
    axs[1].plot([], [], color="#000", lw=0.8, ls="-.", label="direct LS"); axs[1].legend(frameon=False, fontsize=6, loc="lower left")
    fig.suptitle((title or "DINOv3 early features raise success and widen the capture range") + " (116 test signs × 8 starts; dots = seeds, tick = mean)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(path or os.path.join(OUT, "feat_summary.png")); plt.close(fig)


def sweep(df, key, cond, step):
    vs, ys = None, []
    for s in SEEDS:
        sub = df[(df.method == key.format(s)) & df.cond.str.startswith(cond + "@") & (df.step == step)]
        if not len(sub):
            continue
        v = sub.cond.str.split("@").str[1].astype(float).values; o = np.argsort(v); vs = v[o]; ys.append(sub.succ.values[o])
    return vs, (np.array(ys) if ys else None)


def fig_sweeps(step=100, path=None, arms=None):
    arms = arms or ARMS
    df, _ = load()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, cond, xl in zip(axs, ["sweep_t", "sweep_s"], ["initial translation (box sizes)", "initial scale factor"]):
        for key, lab, col, ls, mk in arms:
            v, Y = sweep(df, key, cond, step)
            if Y is None:
                continue
            ax.fill_between(v, Y.min(0), Y.max(0), color=col, alpha=0.12, lw=0); ax.plot(v, Y.mean(0), color=col, ls=ls, lw=1.2, label=lab)
        sub = df[(df.method == "ls_reference") & df.cond.str.startswith(cond + "@")]
        v = sub.cond.str.split("@").str[1].astype(float).values; o = np.argsort(v)
        ax.plot(v[o], sub.succ.values[o], color="#000", lw=1.0, ls="-.", label="direct LS (240 its)")
        if cond == "sweep_s":
            ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([0.6, 0.8, 1, 1.25, 1.6])
            ax.xaxis.set_major_formatter(fmt); ax.axvspan(1 / 1.25, 1.25, color="#000", alpha=0.04, lw=0)
        else:
            ax.axvspan(0, 0.3, color="#000", alpha=0.04, lw=0)
        ax.set_xlabel(xl); ax.set_ylim(-0.02, 1.02)
    axs[0].set_ylabel(f"success at step {step}")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6, loc="lower center", ncol=3)
    fig.suptitle(f"Success vs pure translation / scale perturbation (step {step}; mean of 3 seeds, band = seed range; gray = training range)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig(path or os.path.join(OUT, "feat_success_vs_displacement.png")); plt.close(fig)


def fig_iterations(path=None, arms=None, title0=None):
    arms = arms or ARMS
    from eval_aam import REC
    _, C = load()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for key, lab, col, ls, mk in arms:
        I, Dn = [], []
        for s in SEEDS:
            k = f"{key.format(s)}|dist_train|iou"
            if k in C:
                I.append(C[k].mean(1))
                if f"{key.format(s)}|dist_train|dnorm_pose" in C and "search" not in key:
                    Dn.append(C[f"{key.format(s)}|dist_train|dnorm_pose"])
        if not I:
            continue
        t = np.array(REC); axs[0].plot(np.maximum(t, 0.7), np.mean(I, 0), color=col, ls=ls, marker=mk, ms=2, lw=1.1, label=lab)
        if Dn:
            axs[1].plot(np.arange(1, 101), np.mean(Dn, 0), color=col, ls=ls, lw=1.1)
    for ax in axs:
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(fmt); ax.axvline(10, color="#444", lw=0.6, ls=":"); ax.set_xlabel("iteration")
    axs[0].set_ylabel("mean IoU vs LS target"); axs[0].set_title(title0 or "Feature fitters converge faster and higher", loc="left")
    axs[1].set_yscale("log"); axs[1].set_ylabel("mean ‖predicted pose correction‖"); axs[1].set_title("Pose correction decays toward 0", loc="left")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6, loc="lower center", ncol=3)
    fig.suptitle("Training-distribution starts on test signs (mean of 3 seeds; dotted = BPTT horizon; step 0 at x=0.7)", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(path or os.path.join(OUT, "feat_iterations.png")); plt.close(fig)


ARMS_LIN = [("classic_linear_ls_s{}_proj_search", "pixels: linear, classic AAM search", GREY, "--", "s"),
            ("bptt_linear_ls_s{}_proj", "pixels: linear BPTT", ORANGE, "--", "o"),
            ("bptt_cnn_ls_s{}_proj", "pixels: CNN BPTT", BLUE, "--", "o"),
            ("feat_classic_linear_pca_s{}_search", "DINOv3 + PCA: linear, classic AAM search", GREY, "-", "s"),
            ("feat_classic_linear_pca_s{}_dynamics", "DINOv3 + PCA: linear ridge, plain dynamics", PURPLE, "-", "d"),
            ("feat_bptt_linear_pca_s{}", "DINOv3 + PCA: linear BPTT (from ridge)", ORANGE, "-", "o"),
            ("feat_crbp_linear_pca_s{}_ftbptt", "DINOv3 + PCA: linear C-RBP from BPTT", GREEN, "-", "^"),
            ("feat_bptt_pca_s{}", "DINOv3 + PCA: CNN BPTT", BLUE, "-", "o")]


def linear_figures():
    fig_summary(os.path.join(OUT, "feat_linear_summary.png"), ARMS_LIN, "Linear vs CNN regressors on pixels and DINOv3 features")
    fig_sweeps(100, os.path.join(OUT, "feat_linear_sweeps.png"), ARMS_LIN)
    fig_iterations(os.path.join(OUT, "feat_linear_iterations.png"), ARMS_LIN, "Linear and CNN fitters, IoU over iterations")


if __name__ == "__main__":
    fig_summary(); fig_sweeps(); fig_iterations(); linear_figures()
