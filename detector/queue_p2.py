"""Sequential GPU queue: everything downstream of the retrained proposal network (TMPL30_VER=_p2, PROP_RUNS=props_runs).

One process at a time; a step is skipped when its output exists. Status: queue_p2_status.json, logs in queue_p2_logs/.
Usage: python queue_p2.py [stage ...]   stages: props jitter templates lvpca fam greedy capture  (default: all, in order)
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
LOGS = os.path.join(HERE, "queue_p2_logs"); os.makedirs(LOGS, exist_ok=True)
STATUS = os.path.join(HERE, "queue_p2_status.json")
status = json.load(open(STATUS)) if os.path.exists(STATUS) else {}
STAGES = sys.argv[1:] or ["props", "jitter", "templates", "lvpca", "fam", "greedy", "capture"]
BASE = {"TMPL30_VER": "_p2", "PROP_RUNS": os.path.join(HERE, "props_runs"), "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE, "PYTHONUNBUFFERED": "1"}
K = range(5)
P = lambda *a: os.path.join(HERE, *a)


def step(name, args, out, env=None, cwd=HERE):
    if out and os.path.exists(out):
        status[name] = status.get(name) or "ok (exists)"; return
    e = dict(os.environ); e.pop("PYTHONSAFEPATH", None)
    for k_ in ("TMPL30_FEAT", "TMPL30_TAG", "TMPL30_MODES", "TMPL30_TRAIN_MODES", "LVPCA_FEAT", "LVPCA_DATASET", "LVPCA_SPLIT"):
        e.pop(k_, None)
    e.update(BASE); e.update(env or {})
    t0 = time.time(); log = os.path.join(LOGS, name + ".log")
    with open(log, "w") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=e)
    tail = [l.strip() for l in open(log, errors="replace") if "operon" not in l and "[sandbox]" not in l and l.strip()][-2:]
    status[name] = f"rc {r.returncode} {time.time() - t0:.0f}s | " + " | ".join(tail)[-300:]
    json.dump(status, open(STATUS, "w"), indent=1)
    print(name, status[name], flush=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {name}")
    if out and out.endswith(".done"):
        open(out, "w").write(status[name])


Y = {"TMPL30_FEAT": "yolo"}; DJ = {"TMPL30_FEAT": "dinov3", "TMPL30_TAG": "_jit"}; DC = {"TMPL30_FEAT": "dinov3"}
GREEDY_ENV = {"TMPL30_MODES": "all", "TMPL30_TRAIN_MODES": "all"}
for stage in STAGES:
    if stage == "props":                       # top-300 windows by pi, train / held-out / test
        for k in K:
            step(f"props_k{k}", ["dump_props.py", str(k)], P("props_p2", f"sp{k}_train_all.npz"))
    if stage == "jitter":                      # CPU: jitter fit to the first-refined window per sign, then the crops
        step("fit_jitter", ["fit_jitter.py"], P("tmpl30_p2", "jitter_params.json"))
        step("jitcrops", ["tmpl30_jitcrops.py"], P("tmpl30_p2", "jit_crops_val.npz"))
        for k in K:                            # centered DINOv3 templates do not depend on the proposals: reuse
            d = P("tmpl30_p2", f"k{k}"); os.makedirs(d, exist_ok=True)
            if not os.path.exists(os.path.join(d, "templates_anchor.pt")):
                shutil.copy(P("tmpl30", f"k{k}", "templates_anchor.pt"), d)
    if stage == "templates":
        for k in K:
            step(f"yolo_jit_k{k}", ["tmpl30_train.py", str(k), "--jit", "--pert", "0.3,0.6,0.25", "--tag", "_jit"], P("tmpl30_yolo_p2", f"k{k}", "templates_jit.pt"), Y)
            step(f"dino_jit_k{k}", ["tmpl30_train.py", str(k), "--jit", "--pert", "0.3,0.6,0.25", "--tag", "_jit"], P("tmpl30_jit_p2", f"k{k}", "templates_jit.pt"), DJ)
            step(f"yolo_cen_k{k}", ["tmpl30_train.py", str(k)], P("tmpl30_yolo_p2", f"k{k}", "templates.pt"), Y)
        step("yolo_anchor_k0", ["tmpl30_train.py", "0", "--pert", "0.3,0.6,0.25", "--tag", "_anchor"], P("tmpl30_yolo_p2", "k0", "templates_anchor.pt"), Y)
    if stage == "lvpca":                       # speed-limit-40 YOLOv8s CNN BPTT row on the new trunk
        LV = RP.FITTING
        for k in K:
            env = {"LVPCA_DATASET": "sign40", "LVPCA_FEAT": "yolop"}
            step(f"sign40_k{k}_build", ["build_yolo_feats.py", str(k)], os.path.join(LV, "outputs", "splits", f"k{k}", "feat_appearance_yolop.pt"), env, LV)
            step(f"sign40_k{k}_cv", ["cv_job.py", str(k), "yolop_pca_cnn_bptt"], P("queue_p2_logs", f"sign40_k{k}_cv.done"), env, LV)
    if stage == "fam":
        for k in K:
            step(f"fam_ycnn_k{k}", ["fam_eval.py", str(k), "ycnn"], P("fam_eval", f"sp{k}_ycnn_p2.csv"))
    if stage == "greedy":
        step("greedy_yolo_jit", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_jit.pt"],
             P("tmpl30_yolo_p2", "results_greedy", "sp4_all_lpy.json"), {**Y, **GREEDY_ENV})
        step("readers_yolo", ["tmpl30_greedy_readers.py", "0,1,2,3,4"], P("tmpl30_yolo_p2", "results_greedy", "sp4_all_lpyd.json"), {**Y, **GREEDY_ENV})
        step("greedy_dino_jit", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_jit.pt"],
             P("tmpl30_jit_p2", "results_greedy", "sp4_all_lp2.json"), {**DJ, **GREEDY_ENV})
        step("greedy_dino_cen", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_anchor.pt"],
             P("tmpl30_p2", "results_greedy", "sp4_all_lp2.json"), {**DC, **GREEDY_ENV})
    if stage == "capture":
        step("cap_dino_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--tmpl", "templates_anchor.pt"], P("tmpl30_p2", "k0", "capture2_all_templates_anchor.csv"), DC)
        step("cap_dino_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--tmpl", "templates_jit.pt"], P("tmpl30_jit_p2", "k0", "capture2_all_templates_jit.csv"), DJ)
        step("cap_yolo_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--tmpl", "templates_anchor.pt"], P("tmpl30_yolo_p2", "k0", "capture2_all_templates_anchor.csv"), Y)
        step("cap_yolo_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--tmpl", "templates_jit.pt"], P("tmpl30_yolo_p2", "k0", "capture2_all_templates_jit.csv"), Y)
        step("cap_dino_gt", ["tmpl30_capture.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P("tmpl30_p2", "k0", "capture_all_templates_anchor_gtcrop.csv"), DC)
        step("cap_yolo_gt", ["tmpl30_capture.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P("tmpl30_yolo_p2", "k0", "capture_all_templates_anchor_gtcrop.csv"), Y)
json.dump(status, open(STATUS, "w"), indent=1)
print("queue done", flush=True)
