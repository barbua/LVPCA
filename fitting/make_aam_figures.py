"""Figures for the recurrent AAM study (run with the gpu env)."""
import json, math, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_figures  # noqa: F401  (shared rcParams)
from aam_model import AAM, OUT, load_split, box_iou
from train_aam import LinearReg, make_reg, load_targets, RUNS

BLUE, RED, GREY, ORANGE, GREEN = "#1f4e79", "#c0504d", "#7f7f7f", "#d08b2c", "#4a8c5c"
fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")


def load_reg(aam, name):
    ck = torch.load(os.path.join(RUNS, name + ".pt"))
    reg = make_reg(ck["reg"], aam, ck.get("project", False)); reg.load_state_dict(ck["state_dict"]); reg.eval()
    return reg, ck


@torch.no_grad()
def displacement_response(aam, reg, I, h_tgt, dim, offsets):
    """Displace one pose coordinate of the target state by each offset (in patch units:
    box sizes for x/y, log-scale for scale) and return the predicted correction for it."""
    out = []
    for o in offsets:
        d = torch.zeros_like(h_tgt)
        if dim == "scale":
            d[:, 2] = o; d[:, 3] = o
        else:
            d[:, {"x": 0, "y": 1}[dim]] = o
        h = aam.apply(h_tgt, d)
        pred = reg(aam.reg_input(I, h), aam)
        out.append((pred[:, 2] + pred[:, 3]) / 2 if dim == "scale" else pred[:, {"x": 0, "y": 1}[dim]])
    return torch.stack(out, 0).cpu().numpy()       # (n_off, B)


def fig_classic_prediction(aam, name="classic_linear_ls_s0", path=None):
    reg, ck = load_reg(aam, name)
    I, _ = load_split("test"); h = load_targets()["test"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, dim, xl, lim in zip(axs, ["x", "y", "scale"],
                                ["actual x displacement (box widths)", "actual y displacement (box heights)",
                                 "actual log-scale displacement"], [0.6, 0.6, 0.5]):
        offs = np.linspace(-lim, lim, 25)
        P = -displacement_response(aam, reg, I, h, dim, offs)     # predicted displacement = -correction
        m, sd = P.mean(1), P.std(1)
        ax.plot(offs, offs, color=GREY, lw=0.7, ls=":")
        ax.fill_between(offs, m - sd, m + sd, color=BLUE, alpha=0.2, lw=0)
        ax.plot(offs, m, color=BLUE, lw=1.3)
        ax.axvspan(-{"x": .3, "y": .3, "scale": math.log(1.25)}[dim], {"x": .3, "y": .3, "scale": math.log(1.25)}[dim],
                   color="#000", alpha=0.04, lw=0)
        ax.set_xlabel(xl); ax.axhline(0, color="#444", lw=0.5)
    axs[0].set_ylabel("predicted displacement")
    fig.suptitle(f"Classic AAM regressor: translation has the right sign inside the training range (shaded) but\n"
                 f"scale is barely predicted  (n={len(I)} test signs; dotted = ideal; band = ±1 sd)", x=0.01, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(path or os.path.join(OUT, "aam_classic_prediction.png")); plt.close(fig)


# ---------------------------------------------------------------- evaluation figures
ARMS = [  # key prefix, label, color, linestyle
    ("classic_linear_ls_s{}_search", "classic AAM (step search)", GREY, "--"),
    ("classic_linear_ls_s{}_dynamics", "classic AAM as dynamics", GREY, ":"),
    ("bptt_linear_ls_s{}", "linear, BPTT", BLUE, "--"),
    ("rbp_linear_ls_s{}", "linear, RBP", ORANGE, "--"),
    ("crbp_linear_ls_s{}", "linear, C-RBP", RED, "--"),
    ("bptt_cnn_ls_s{}", "CNN, BPTT", BLUE, "-"),
    ("rbp_cnn_ls_s{}", "CNN, RBP", ORANGE, "-"),
    ("crbp_cnn_ls_s{}", "CNN, C-RBP", RED, "-"),
]
SEEDS = [0, 1, 2]


def load_eval():
    import pandas as pd
    df = pd.read_csv(os.path.join(OUT, "aam_eval.csv"))
    C = np.load(os.path.join(OUT, "aam_eval_curves.npz"))
    return df, C


def arm_rows(df, key, cond, step):
    out = []
    for s in SEEDS:
        r = df[(df.method == key.format(s)) & (df.cond == cond) & (df.step == step)]
        if len(r):
            out.append(r.iloc[0])
    return out


def fig_training_curves(path=None):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, reg in zip(axs, ["linear", "cnn"]):
        for m, col in [("bptt", BLUE), ("rbp", ORANGE), ("crbp", RED)]:
            for s in SEEDS:
                f = os.path.join(RUNS, f"{m}_{reg}_ls_s{s}.pt")
                if not os.path.exists(f):
                    continue
                H = torch.load(f)["history"]
                ax.plot([h["it"] for h in H], [h["val_iou"] for h in H], color=col, lw=1.0, alpha=0.8,
                        label={"bptt": "BPTT", "rbp": "RBP", "crbp": "C-RBP"}[m] if s == 0 else None)
        ax.set_xlabel("training step"); ax.set_title(f"{'Linear' if reg == 'linear' else 'CNN'} regressor", loc="left")
    axs[0].set_ylabel(f"inner-val mean IoU after {10} steps"); axs[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Model-selection curves (inner validation split, 77 signs × 4 starts; one line per seed)", x=0.01, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(path or os.path.join(OUT, "aam_training_curves.png")); plt.close(fig)


def _sweep_curve(df, key, cond, step):
    vals, ys = None, []
    for s in SEEDS:
        sub = df[(df.method == key.format(s)) & df.cond.str.startswith(cond + "@") & (df.step == step)]
        if not len(sub):
            continue
        v = sub.cond.str.split("@").str[1].astype(float).values; o = np.argsort(v)
        vals = v[o]; ys.append(sub.succ.values[o])
    return vals, (np.array(ys) if ys else None)


SWEEP_ARMS = ["classic AAM (step search)", "linear, BPTT", "CNN, BPTT", "CNN, RBP", "CNN, C-RBP"]


def fig_success_vs_displacement(path=None):
    df, _ = load_eval()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True, sharex="col")
    for row, step in enumerate([10, 100]):
        for col, (cond, xl) in enumerate(zip(["sweep_t", "sweep_s"], ["initial translation (box sizes)", "initial scale factor"])):
            ax = axs[row, col]
            for key, lab, colr, ls in ARMS:
                if lab not in SWEEP_ARMS:
                    continue
                v, Y = _sweep_curve(df, key, cond, step)
                if Y is None:
                    continue
                ax.fill_between(v, Y.min(0), Y.max(0), color=colr, alpha=0.12, lw=0)
                ax.plot(v, Y.mean(0), color=colr, ls=ls, lw=1.3, label=lab)
            sub = df[(df.method == "ls_reference") & df.cond.str.startswith(cond + "@")]
            v = sub.cond.str.split("@").str[1].astype(float).values; o = np.argsort(v)
            ax.plot(v[o], sub.succ.values[o], color="#000", lw=1.0, ls="-.", label="direct LS (LM, 240 its)")
            if cond == "sweep_s":
                ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_xticks([0.6, 0.8, 1, 1.25, 1.6]); ax.xaxis.set_major_formatter(fmt)
                ax.axvspan(1 / 1.25, 1.25, color="#000", alpha=0.04, lw=0)
            else:
                ax.axvspan(0, 0.3, color="#000", alpha=0.04, lw=0)
            if row == 1:
                ax.set_xlabel(xl)
            if col == 0:
                ax.set_ylabel(f"success at step {step}")
            ax.set_ylim(-0.02, 1.02)
    axs[0, 1].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Success (IoU ≥ 0.8 vs LS target) from pure translation or scale perturbations "
                 "(116 test signs; mean of 3 seeds, band = seed range; gray = training range)", x=0.01, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(path or os.path.join(OUT, "aam_success_vs_displacement.png")); plt.close(fig)


def fig_iterations(cond="dist_train", path=None):
    from eval_aam import REC
    _, C = load_eval()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for key, lab, col, ls in ARMS:
        ious, dns = [], []
        for s in SEEDS:
            k = f"{key.format(s)}|{cond}|iou"
            if k in C:
                ious.append(C[k].mean(1)); dns.append(C[f"{key.format(s)}|{cond}|dnorm"])
        if not ious:
            continue
        ious, dns = np.array(ious), np.array(dns)
        t = np.array(REC)
        axs[0].plot(np.maximum(t, 0.7), ious.mean(0), color=col, ls=ls, lw=1.2, marker="o", ms=1.5, label=lab)
        axs[0].fill_between(np.maximum(t, 0.7), ious.min(0), ious.max(0), color=col, alpha=0.12, lw=0)
        tt = np.arange(1, dns.shape[1] + 1)
        axs[1].plot(tt, dns.mean(0), color=col, ls=ls, lw=1.2, label=lab)
    for ax in axs:
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(fmt); ax.axvline(10, color="#444", lw=0.6, ls=":")
        ax.set_xlabel("iteration")
    axs[0].set_ylabel("mean IoU vs LS target")
    axs[0].set_title("BPTT peaks at T=10, then drifts; C-RBP keeps improving", loc="left")
    axs[1].set_yscale("log"); axs[1].set_ylabel("mean ‖predicted correction‖")
    axs[1].set_title("C-RBP's correction keeps shrinking; BPTT's grows", loc="left")
    hnd, lab = axs[1].get_legend_handles_labels()
    fig.legend(hnd, lab, frameon=False, fontsize=6, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Training-distribution starts on test signs (116 signs × 8 starts; mean of 3 seeds; dotted = BPTT horizon; step 0 at x=0.7).\n"
                 "The classic curve reaches 0 because its step search stops accepting steps, not by contraction.", x=0.01, ha="left", fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(path or os.path.join(OUT, "aam_iterations.png")); plt.close(fig)


@torch.no_grad()
def fig_sequences(aam, names, n_signs=4, steps=(0, 1, 2, 5, 10, 100), seed=5, path=None):
    import matplotlib.patches as mpa
    from train_aam import step as dyn_step
    I, _ = load_split("test"); h_ls = load_targets()["test"]
    g = torch.Generator(device=I.device).manual_seed(seed)
    idx = torch.randperm(len(I), generator=g, device=I.device)[:n_signs]
    from aam_model import perturb_pose
    p0 = perturb_pose(h_ls[idx, :4], g, 0.3, 0.25, 0.1)
    fig, axs = plt.subplots(n_signs * len(names), len(steps), figsize=(0.95 * len(steps), 1.0 * n_signs * len(names)))
    for mi, (name, lab) in enumerate(names):
        reg, _ = load_reg(aam, name)
        h = aam.init_state(I[idx], p0)
        if getattr(reg, "project", False):
            h = aam.complete(I[idx], h[:, :4])
        traj = {0: h}
        for t in range(1, max(steps) + 1):
            h, _ = dyn_step(aam, reg, I[idx], h); traj[t] = h
        for si in range(n_signs):
            row = mi * n_signs + si
            for ci, t in enumerate(steps):
                ax = axs[row, ci]; ax.imshow(I[idx[si]].permute(1, 2, 0).cpu().numpy())
                for hh, col, lw in [(h_ls[idx[si]], "#ffd400", 0.6), (traj[t][si], RED, 1.0)]:
                    cx, cy, w, hgt = hh[0].item(), hh[1].item(), hh[2].exp().item(), hh[3].exp().item()
                    ax.add_patch(mpa.Rectangle((cx - w / 2 - 0.5, cy - hgt / 2 - 0.5), w, hgt, fill=False, ec=col, lw=lw))
                ax.set_xlim(20, 140); ax.set_ylim(140, 20); ax.set_xticks([]); ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"t={t}", fontsize=7)
                if ci == 0 and si == 0:
                    ax.set_ylabel(lab, fontsize=6)
    fig.suptitle("Fitting sequences on test signs (red = current box, yellow = LS target)", x=0.01, ha="left", fontsize=8)
    fig.tight_layout(); fig.savefig(path or os.path.join(OUT, "aam_sequences.png")); plt.close(fig)


# ---------------------------------------------------------------- v2: projected appearance + fine-tuned C-RBP
ARMS_V2 = [  # key, label, color, linestyle, marker
    ("classic_linear_ls_s{}_search", "classic AAM, step search (predicted app.)", GREY, "--", "s"),
    ("classic_linear_ls_s{}_proj_search", "classic AAM, step search (projected app.)", GREY, "-", "s"),
    ("bptt_cnn_ls_s{}", "CNN BPTT, predicted app. (lr 1e-3)", BLUE, "--", "o"),
    ("bptt_cnn_ls_s{}_lr1e-4", "CNN BPTT, predicted app. (lr 1e-4)", BLUE, ":", "o"),
    ("crbp_cnn_ls_s{}", "CNN C-RBP, predicted app.", RED, "--", "^"),
    ("crbp_cnn_ls_s{}_ftbptt", "CNN C-RBP from BPTT, predicted app.", RED, ":", "^"),
    ("bptt_cnn_ls_s{}_proj", "CNN BPTT, projected app.", BLUE, "-", "o"),
    ("crbp_cnn_ls_s{}_proj", "CNN C-RBP, projected app.", RED, "-", "^"),
    ("crbp_cnn_ls_s{}_proj_ftbptt", "CNN C-RBP from BPTT, projected app.", GREEN, "-", "^"),
    ("rbp_cnn_ls_s{}_proj", "CNN RBP, projected app.", ORANGE, "-", "v"),
    ("bptt_linear_ls_s{}_proj", "linear BPTT, projected app.", "#8a6bb0", "-", "d"),
]


def load_eval_all():
    import pandas as pd
    df = pd.read_csv(os.path.join(OUT, "aam_eval_all.csv"))
    C = dict(np.load(os.path.join(OUT, "aam_eval_curves.npz")))
    if os.path.exists(os.path.join(OUT, "aam_eval_curves_v2.npz")):
        C.update(dict(np.load(os.path.join(OUT, "aam_eval_curves_v2.npz"))))
    return df, C


def fig_v2_summary(cond="dist_train", path=None):
    """Success at step 10 vs step 100 per arm (dots = seeds, bar = mean)."""
    df, _ = load_eval_all()
    arms = [a for a in ARMS_V2 if any(len(df[(df.method == a[0].format(s)) & (df.cond == cond)]) for s in SEEDS)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(arms))[::-1]
    for yi, (key, lab, col, ls, mk) in zip(y, arms):
        for off, step, face in [(-0.17, 10, "white"), (0.17, 100, col)]:
            v = np.array([df[(df.method == key.format(s)) & (df.cond == cond) & (df.step == step)].succ.values[0]
                          for s in SEEDS if len(df[(df.method == key.format(s)) & (df.cond == cond) & (df.step == step)])])
            ax.plot([v.min(), v.max()], [yi + off] * 2, color=col, lw=1.0)
            ax.scatter(v, [yi + off] * len(v), s=10, facecolor=face, edgecolor=col, lw=0.8, zorder=3)
            ax.plot([v.mean()] * 2, [yi + off - 0.12, yi + off + 0.12], color=col, lw=2.0)
    ls_ = df[(df.method == "ls_reference") & (df.cond == cond)]
    if len(ls_):
        ax.axvline(ls_.succ.values[0], color="#000", lw=0.8, ls="-.")
        ax.text(ls_.succ.values[0], y.max() + 0.6, " direct LS", fontsize=6, va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([a[1] for a in arms], fontsize=6)
    ax.set_xlabel("success rate (IoU ≥ 0.8 vs LS target)"); ax.set_xlim(-0.02, 1.0)
    ax.scatter([], [], s=10, facecolor="white", edgecolor="#444", label="step 10 (BPTT horizon)")
    ax.scatter([], [], s=10, facecolor="#444", edgecolor="#444", label="step 100")
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    ax.set_title(f"Test signs, {'training-distribution' if cond == 'dist_train' else 'wide'} starts: "
                 "dots = seeds, tick = mean (n=116×8 starts)", loc="left")
    fig.tight_layout(); fig.savefig(path or os.path.join(OUT, f"aam_v2_summary_{cond}.png")); plt.close(fig)


def fig_v2_iterations(cond="dist_train", path=None):
    from eval_aam import REC
    _, C = load_eval_all()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for key, lab, col, ls, mk in ARMS_V2:
        ious, dns = [], []
        for s in SEEDS:
            k = f"{key.format(s)}|{cond}|iou"
            if k in C:
                ious.append(C[k].mean(1))
                kp = f"{key.format(s)}|{cond}|dnorm_pose"
                if kp in C:
                    dns.append(C[kp])
        if not ious:
            continue
        ious = np.array(ious); t = np.array(REC)
        axs[0].plot(np.maximum(t, 0.7), ious.mean(0), color=col, ls=ls, lw=1.1, marker=mk, ms=2, label=lab)
        if dns and "search" not in key:
            dns = np.array(dns); axs[1].plot(np.arange(1, dns.shape[1] + 1), dns.mean(0), color=col, ls=ls, lw=1.1, label=lab)
    for ax in axs:
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(fmt); ax.axvline(10, color="#444", lw=0.6, ls=":")
        ax.set_xlabel("iteration")
    axs[0].set_ylabel("mean IoU vs LS target"); axs[0].set_title("Projected appearance removes the post-horizon drift", loc="left")
    axs[1].set_yscale("log"); axs[1].set_ylabel("mean ‖predicted pose correction‖"); axs[1].set_title("Pose correction over iterations", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=5.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Training-distribution starts on test signs (mean of 3 seeds; dotted = BPTT horizon; step 0 at x=0.7). "
                 "Right panel: pose components of the correction only (comparable across modes).", x=0.01, ha="left", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig(path or os.path.join(OUT, "aam_v2_iterations.png")); plt.close(fig)


if __name__ == "__main__":
    aam = AAM(k=20)
    which = sys.argv[1:] or ["classic", "train", "eval"]
    if "classic" in which:
        fig_classic_prediction(aam)
    if "train" in which:
        fig_training_curves()
    if "eval" in which:
        fig_success_vs_displacement(); fig_iterations()
        fig_sequences(aam, [("bptt_cnn_ls_s0", "CNN, BPTT"), ("crbp_cnn_ls_s0", "CNN, C-RBP")])
