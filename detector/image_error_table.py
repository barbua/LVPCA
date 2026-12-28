"""Image error of tab:app, its paired tests, and the bold and dagger marks of the accuracy columns, from the per-partition result files.
Image error: fraction of the 646 test images with a wrong image label (class of the most confident detection above the image
threshold, or empty; the true label is the class of the largest clean sign, or empty). Class error: the same over the 323 images
with a sign. False alarms: the 323 images without a sign that get a class. p: two-sided paired t-test over the five partitions.
The frame rows cut the crops from the 960x1280 frame (f0: templates and reader unchanged; f1: retrained).
Writes image_error.csv, image_error_tests.csv and table4_marks.csv to the working directory."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, json, numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); N, NS = 646, 323; FR, REF, L1 = 20.71, 1.13555, 12297
def template(root, tag):
    out = []
    for k in range(5):
        r = json.load(open(os.path.join(H, root, "results_greedy", f"sp{k}_all_lp{tag}.json")))["arms"]["full"]; e = r[max(r, key=lambda t: r[t]["heldout_mAP"])]["test"]
        out.append((e["mAP"], e["box_recall"], e["image_error"], e["class_error_signal"], e["refinements_per_image"]))
    return out
def full(name):
    out = []
    for k in range(5):
        e = json.load(open(os.path.join(RP.MC, "runs", name % k if k else name.replace("_sp%d", "0"), "test_metrics.json"))); out.append((e["mAP"], e["box_recall"], e["image_error"], e["class_error_signal"], np.nan))
    return out
v8n = pd.read_csv(os.path.join(RP.YOLOV8N, "yolov8n_partitions.csv"))
R = {"YOLOv8s": full("yolov8s_sp%d"), "YOLOv8n": [(r.mAP, r.box_recall, r.image_error, r.class_error, np.nan) for r in v8n.itertuples()], "YOLOv8s, frozen backbone": full("yolov8s_frozen_sp%d"),
     "DINOv3 templates": template("tmpl30_jit_c3", "2"), "YOLOv8s templates": template("tmpl30_yolo_c3", "ycf2"), "YOLOv8s templates, all layers frozen": template("tmpl30_yolo_c3", "y"),
     "trunk fine-tuned (rerun)": template("tmpl30_yolo_t3", "ycf2"),
     "frame crops": template("tmpl30_yolo_f0", "ycf2"), "frame crops, retrained": template("tmpl30_yolo_f1", "ycf2")}
C = ["mAP", "box_recall", "image_error", "class_error", "refinements"]
A = {n: pd.DataFrame(v, columns=C) for n, v in R.items()}
for d in A.values():
    d["false_alarm"] = (d.image_error * N - d.class_error * NS) / (N - NS)
S = pd.DataFrame({n: {**{f"{c}{s}": getattr(d[c], f)() for c in C + ["false_alarm"] for s, f in (("", "mean"), ("_sd", "std"))}, "gmac": FR + REF * d.refinements.mean(), "data_reduction_L1": 960 * 1280 * 3 / (L1 * d.refinements.mean())} for n, d in A.items()}).T
S.to_csv("image_error.csv"); print(S.round(4)[C + ["image_error_sd", "false_alarm", "gmac", "data_reduction_L1"]].to_string())
T = [dict(a=a, b=b, metric=m, diff=(A[a][m] - A[b][m]).mean(), lower=int((A[a][m] < A[b][m]).sum()), p=stats.ttest_rel(A[a][m], A[b][m]).pvalue)
     for a in list(A)[3:] for b in ("YOLOv8s", "YOLOv8n") for m in ("image_error", "class_error", "false_alarm", "mAP")]
pd.DataFrame(T).to_csv("image_error_tests.csv", index=False); print(pd.DataFrame(T).round(4).to_string())

# ---------------- accuracy columns of tab:app: bold = best mean; dagger = not significantly worse than the best
# (one-sided paired t-test over the five partitions, p >= 0.05). The fine-tuned trunk uses the stored run of itp4/.
def tuned():
    out = []
    for k in range(5):
        r = json.load(open(os.path.join(H, "itp4", "iters", "results", f"sp{k}_s3.json"))); e = r["taus"][r["heldout_tau"]]["test"]
        out.append((e["mAP"], e["box_recall"], e["image_error"], e["class_error_signal"], e["refinements_per_image"]))
    return pd.DataFrame(out, columns=C)
B = {n: A[n] for n in ("YOLOv8s", "YOLOv8n", "YOLOv8s, frozen backbone", "DINOv3 templates", "YOLOv8s templates", "YOLOv8s templates, all layers frozen")}
B["Fine-tuned with the proposal heads"] = tuned()
cells, P = {n: [] for n in B}, []
for m, sign in (("mAP", 1), ("box_recall", 1), ("image_error", -1), ("class_error", -1)):
    best = max(B, key=lambda n: sign * B[n][m].mean())
    for n, d in B.items():
        p = np.nan if n == best else stats.ttest_rel(sign * B[best][m], sign * d[m], alternative="greater").pvalue
        t = f"{d[m].mean():.3f} $\\pm$ {d[m].std():.3f}"; P.append(dict(method=n, metric=m, best=best, p_one_sided=p))
        cells[n].append(f"\\textbf{{{t}}}" if n == best else t + ("$^{\\dagger}$" if p >= 0.05 else ""))
pd.DataFrame(P).to_csv("table4_marks.csv", index=False)
print("\n" + "\n".join(f"{n} & " + " & ".join(c) + " \\\\" for n, c in cells.items()))
