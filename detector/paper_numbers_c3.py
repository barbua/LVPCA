"""All detector numbers of the paper for the frozen-COCO-trunk detector (tables tab:app, tab:frame_budget, tab:ablation and the text):
arms at the held-out threshold, paired tests, fixed thresholds, proposal coverage, detection time. Writes CSVs to the cwd."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, json, numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); PY = H; MC = RP.MC
M = ["mAP", "box_recall", "class_error"]; FR, REF = 20.71, 1.13555
def arm(root, tag):
    rows, ops = [], []
    for k in range(5):
        r = json.load(open(os.path.join(root, "results_greedy", f"sp{k}_all_lp{tag}.json")))["arms"]["full"]; t = max(r, key=lambda x: r[x]["heldout_mAP"])
        for tt, v in r.items():
            e = v["test"]; d = dict(split=k, tau=float(tt), mAP=e["mAP"], box_recall=e["box_recall"], class_error=e["class_error_signal"], image_error=e["image_error"], refinements=e["refinements_per_image"])
            ops.append(d)
            if tt == t: rows.append(d)
    return pd.DataFrame(rows).set_index("split"), pd.DataFrame(ops)
A = {}
A["cenD"], _ = arm(os.path.join(H, "tmpl30_c3"), "2"); A["jitD"], opsD = arm(os.path.join(H, "tmpl30_jit_c3"), "2"); A["yD"], _ = arm(os.path.join(H, "tmpl30_yolo_c3"), "yd")
A["yfro"], _ = arm(os.path.join(H, "tmpl30_yolo_c3"), "y"); A["main"], ops = arm(os.path.join(H, "tmpl30_yolo_c3"), "ycf2")
tu = []
for k in range(5):
    r = json.load(open(os.path.join(PY, "itp4", "iters", "results", f"sp{k}_s3.json"))); e = r["taus"][r["heldout_tau"]]["test"]
    tu.append(dict(split=k, tau=float(r["heldout_tau"]), mAP=e["mAP"], box_recall=e["box_recall"], class_error=e["class_error_signal"], refinements=e["refinements_per_image"]))
A["tuned"] = pd.DataFrame(tu).set_index("split"); A["main20"], _ = arm(os.path.join(H, "tmpl30_yolo_c"), "ycf2")
nt, nt5 = [], []
for k in range(5):
    r = json.load(open(os.path.join(H, "notmpl", "results", f"sp{k}_nt.json"))); e = r["taus"][r["heldout_tau"]]["test"]; e5 = r["taus"]["0.005"]["test"]
    nt.append(dict(split=k, tau=float(r["heldout_tau"]), mAP=e["mAP"], box_recall=e["box_recall"], class_error=e["class_error_signal"], refinements=e["refinements_per_image"])); nt5.append(e5["mAP"])
A["nt"] = pd.DataFrame(nt).set_index("split")
Y = pd.read_csv(os.path.join(H, "yolov8s_partitions.csv")).set_index("split"); A["v8s"] = Y
A["v8n"] = pd.read_csv(os.path.join(RP.YOLOV8N, "yolov8n_partitions.csv")).set_index("split"); A["v8sfz"] = Y[["frozen_mAP", "frozen_box_recall", "frozen_class_error"]].rename(columns=lambda c: c[7:])
print("ARMS"); S = pd.DataFrame({n: {**{m: f"{d[m].mean():.3f} {d[m].std():.3f}" for m in M}, "ref": round(d.refinements.mean(), 2) if "refinements" in d else None, "taus": list(d.tau) if "tau" in d else None} for n, d in A.items()}).T; print(S.to_string())
pd.concat([d.assign(arm=n) for n, d in A.items()]).to_csv("arms_partitions.csv")
print("nt at tau 0.005", np.mean(nt5), "nt GMAC", FR + A["nt"].refinements.mean() * 0.17)
P = []
for a, b in [("main","v8s"),("main","v8n"),("main","v8sfz"),("main","tuned"),("main","yfro"),("main","yD"),("main","jitD"),("main","nt"),("main","main20"),("yfro","v8s"),("yfro","v8sfz"),("yfro","v8n"),("jitD","v8s"),("jitD","v8n"),("cenD","jitD"),("yD","jitD"),("yD","v8s"),("nt","v8s"),("v8n","v8s")]:
    for m in M:
        d = A[a][m] - A[b][m]; P.append(dict(a=a, b=b, metric=m, diff=d.mean(), higher=int((d > 0).sum()), lower=int((d < 0).sum()), p=stats.ttest_rel(A[a][m], A[b][m]).pvalue))
P = pd.DataFrame(P); P.to_csv("paired_tests.csv", index=False); print("\nPAIRS"); print(P.round(4).to_string())
ops.to_csv("operating_points_long.csv", index=False); rows = []
for t, g in list(ops.groupby("tau")) + [("held", A["main"].reset_index())]:
    g = g.set_index("split").sort_index(); r = g.refinements.mean()
    rows.append(dict(tau=t, ref=r, gmac=FR + REF * r, mAP=g.mAP.mean(), rec=g.box_recall.mean(), ce=g.class_error.mean(), bytes=51 * r, **{f"{q}_{n}": v for n in ("v8s", "v8n") for q, v in (("d", (g.mAP - A[n].mAP).mean()), ("p", stats.ttest_rel(g.mAP, A[n].mAP).pvalue), ("higher", int((g.mAP > A[n].mAP).sum())), ("pce", stats.ttest_rel(g.class_error, A[n].class_error).pvalue))}))
O = pd.DataFrame(rows); O.to_csv("operating_points.csv", index=False); print("\nTAU"); print(O.round(4).to_string())
# proposals
sel = [json.load(open(os.path.join(H, "props_runs_coco", f"sp{k}", "selection.json"))) for k in range(5)]
print("\nPROPOSALS T", [s["T"] for s in sel], "epoch", [s["best_epoch"] for s in sel], {q: round(np.mean([s["held_recall_by_T"][str(s["T"])][q] for s in sel]), 3) for q in ("3", "10", "30", "100", "300")})
print("channel var", [json.load(open(os.path.join(H, "tmpl30_yolo_c", f"k{k}", "fit_eval_jit.json"))).get("channel_pca_var") for k in range(5)]); print("jitter", json.load(open(os.path.join(H, "tmpl30_c", "jitter_params.json"))))
_tg = os.path.join(MC, "det_targets_allsl.json"); TG = json.load(open(_tg))["val"] if os.path.exists(_tg) else None
def ious(a, g):
    i = np.clip(np.minimum(a[:, None, 2:4], g[None, :, 2:4]) - np.maximum(a[:, None, :2], g[None, :, :2]), 0, None).prod(-1); ar = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]); return i / (ar(a)[:, None] + ar(g)[None] - i)
for nm, f, key in (("300 windows", "props_c/sp%d_test_all.npz", "d0_anchor"), ("windows read, no template", "notmpl/k%d/greedy_test_all.npz", "d0_anchor"), ("fitted boxes", "tmpl30_yolo_c3/k%d/greedy_test_all.npz", "fit")):
    if TG is None or not all(os.path.exists(os.path.join(H, f % k)) for k in range(5)): print(nm, "coverage skipped: needs the data set and the refinement files"); continue
    cov, med = [], []
    for k in range(5):
        z = np.load(os.path.join(H, f % k)); img = z["d0_img"]; bx = z[key] if key != "fit" else z["d0_fit_box"][np.arange(len(img)), z["d0_fam"]]; b = []
        for i, q in enumerate(z["keys"]):
            g = np.array(TG[str(q)]["gt"], float).reshape(-1, 5)[:, :4]; w = bx[img == i]
            if len(g): b += list(ious(w.astype(float), g).max(0)) if len(w) else [0] * len(g)
        b = np.array(b); cov.append((b >= .5).mean()); med.append(np.median(b))
    print(nm, "IoU>=.5: %.3f  median %.3f" % (np.mean(cov), np.mean(med)), "n", len(b), np.round(cov, 3))
# time
print("\nTIME"); TD = os.path.join(H, "timing_c3"); rec = []; base = {}
q = lambda *p: np.loadtxt(os.path.join(TD, *p))
for m in ("yolov8s", "yolov8n"):
    g = np.array([[q(f"gpu_run{r}", f"{m}_sp{k}.csv").mean() for r in (1, 2, 3)] for k in range(5)]); c = np.array([q("cpu", f"{m}_sp{k}.csv").mean() for k in range(5)])
    base[m, "gpu"], base[m, "cpu"] = np.median(g, 1).mean(), c.mean(); print(m, "gpu runs", g.round(1).tolist(), "mean of medians %.2f" % base[m, "gpu"], "| cpu", c.round(1), "%.1f" % c.mean())
    for k in range(5): rec += [dict(arm=m, dev="gpu", split=k, ms=np.median(g[k])), dict(arm=m, dev="cpu", split=k, ms=c[k])]
for arm_ in ("yolo", "dino"):
    for dev in ("gpu", "cpu"):
        L = []
        for k in range(5):
            D = [pd.read_csv(os.path.join(TD, f"gpu_run{r}", f"{arm_}_gpu_fast_sp{k}.csv")) for r in (1, 2, 3)] if dev == "gpu" else [pd.read_csv(os.path.join(TD, "cpu", f"{arm_}_cpu8_fast_sp{k}.csv"))]
            ms = [d.total_ms.mean() for d in D]; d = D[int(np.argsort(ms)[len(ms) // 2])]; L.append(d); tau = A["main" if arm_ == "yolo" else "jitD"].tau[k]
            print(arm_, dev, k, "n", len(d), "tau", tau, "ref %.2f (stored %.2f, table %.2f)" % (d.n_ref.mean(), d.n_ref_stored.mean(), A["main" if arm_ == "yolo" else "jitD"].refinements[k]), "ms %.1f median %.1f" % (d.total_ms.mean(), d.total_ms.median()), "x YOLOv8s %.2f" % (d.total_ms.mean() / base["yolov8s", dev]), "prop %.1f" % d.prop_ms.mean(), "runs", np.round(ms, 1)); rec.append(dict(arm=arm_, dev=dev, split=k, ms=d.total_ms.mean(), ref=d.n_ref.mean()))
        D = pd.concat(L); n = D.n_ref.sum(); per = lambda q: (q.refine_ms.sum() + q.read_ms.sum()) / q.n_ref.sum(); one, ten = D[D.n_ref == 1], D[D.n_ref > 10]
        print("  =>", arm_, dev, "mean %.1f" % np.mean([d.total_ms.mean() for d in L]), "prop %.1f" % D.prop_ms.mean(), "per ref %.2f" % per(D), {c: round(D[c].sum() / n, 2) for c in ("crop_ms", "fit_ms", "patch_ms", "reader_ms")},
              "| 1-ref (n %d) %.2f (crop+patch %.2f, fit %.2f) >10-ref (n %d) %.2f (crop+patch %.2f, fit %.2f)" % (len(one), per(one), (one.crop_ms + one.patch_ms).sum() / one.n_ref.sum(), one.fit_ms.sum() / one.n_ref.sum(), len(ten), per(ten), (ten.crop_ms + ten.patch_ms).sum() / ten.n_ref.sum(), ten.fit_ms.sum() / ten.n_ref.sum()),
              "| count match %.3f identical %.3f" % ((D.n_ref == D.n_ref_stored).mean(), ((D.n_ref == D.n_ref_stored) & (D.box_maxdiff_px < 1)).mean()), "| GMAC/s prop %.0f ref1 %.0f refall %.0f" % (FR / D.prop_ms.mean() * 1000, REF / per(one) * 1000, REF / per(D) * 1000))
print("YOLOv8s GMAC/s", {d: round(42.9 / base["yolov8s", d] * 1000) for d in ("gpu", "cpu")}); pd.DataFrame(rec).to_csv("timing_partitions.csv", index=False)
