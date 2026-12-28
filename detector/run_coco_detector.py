"""Frozen-COCO-trunk template detector, five partitions (resumable; one GPU process at a time).

Every stage reads the COCO-pretrained YOLOv8s layers 0-4, never trained on MTSD:
  heads     train_heads_coco.py k        -> props_runs_coco/sp{k}   (position head + scale MLP on the frozen trunk)
  props     dump_props.py k           -> props_c/sp{k}_{train,heldout,test}_all.npz (top 300 by pi)
  jitter    fit_jitter.py (partition 0)  -> tmpl30_c/jitter_params.json; tmpl30_jitcrops.py -> tmpl30_c/jit_crops_*.npz
  templates tmpl30_train.py k --jit ...  -> tmpl30_yolo_c/k{k}/templates_jit.pt   (same recipe as the paper's detector)
  greedy    tmpl30_greedy_run2.py        -> tmpl30_yolo_c/results_greedy/sp{k}_all_lpy.json
  readers   tmpl30_greedy_readers.py --variants ycf2 -> sp{k}_all_lpycf2.json  (the paper's reader: COCO trunk, last 2 layers tuned)
Env: TMPL30_VER=_c, PROP_RUNS=props_runs_coco, TMPL30_FEAT=yolo. Logs and status in coco_logs/.
Usage: python run_coco_detector.py [stage ...]
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
LOGS = os.path.join(HERE, "coco_logs"); os.makedirs(LOGS, exist_ok=True)
P = lambda *a: os.path.join(HERE, *a)
BASE = {"TMPL30_VER": "_c", "PROP_RUNS": P("props_runs_coco"), "TMPL30_FEAT": "yolo", "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE,
        "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
GE = {"TMPL30_MODES": "all", "TMPL30_TRAIN_MODES": "all"}
K = range(5)


def log_status(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True); open(os.path.join(LOGS, "status.txt"), "a", encoding="utf-8").write(line + "\n")


def step(name, args, out, env=None):
    if os.path.exists(out):
        return
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "CONDA", "VIRTUAL_ENV")) and k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH", "PYTHONNOUSERSITE")}
    for k_ in ("TMPL30_TAG", "TMPL30_MODES", "TMPL30_TRAIN_MODES", "LVPCA_FEAT", "LVPCA_DATASET", "LVPCA_SPLIT"):
        e.pop(k_, None)
    e.update(BASE); e.update(env or {})
    log_status(f"start {name}")
    t0 = time.time(); log = os.path.join(LOGS, name + ".log")
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=e)
    tail = [l.strip() for l in open(log, errors="replace") if l.strip() and "Ultralytics" not in l][-1:]
    log_status(f"{name}: rc {r.returncode} {time.time() - t0:.0f}s | {''.join(tail)[-200:]}")
    if r.returncode != 0 or not os.path.exists(out):
        raise SystemExit(f"failed: {name} (see coco_logs/{name}.log)")


stages = sys.argv[1:] or ["heads", "props", "jitter", "templates", "greedy", "readers"]
for st in stages:
    if st == "heads":
        for k in K:
            step(f"heads_k{k}", ["train_heads_coco.py", str(k)], P("props_runs_coco", f"sp{k}", "selection.json"))
    if st == "props":
        for k in K:
            step(f"props_k{k}", ["dump_props.py", str(k)], P("props_c", f"sp{k}_train_all.npz"))
    if st == "jitter":
        step("gtcrops", ["tmpl30_crops.py"], P("tmpl30", "gt_crops_train.npz"))
        step("fit_jitter", ["fit_jitter.py", "--split", "0"], P("tmpl30_c", "jitter_params.json"))
        step("jitcrops", ["tmpl30_jitcrops.py"], P("tmpl30_c", "jit_crops_val.npz"))
    if st == "templates":
        step("gtcrops", ["tmpl30_crops.py"], P("tmpl30", "gt_crops_train.npz"))
        for k in K:
            step(f"templates_k{k}", ["tmpl30_train.py", str(k), "--jit", "--pert", "0.3,0.6,0.25", "--tag", "_jit"], P("tmpl30_yolo_c", f"k{k}", "templates_jit.pt"))
    if st == "greedy":
        step("greedy", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_jit.pt"], P("tmpl30_yolo_c", "results_greedy", "sp4_all_lpy.json"), GE)
    if st == "readers":
        step("readers_ycf2", ["tmpl30_greedy_readers.py", "0,1,2,3,4", "--variants", "ycf2"], P("tmpl30_yolo_c", "results_greedy", "sp4_all_lpycf2.json"), GE)
log_status("queue done")
