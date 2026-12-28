"""Sequential GPU queue: everything downstream of the retrained proposal network (TMPL30_VER=_p3, PROP_RUNS=props_runs_h).

One process at a time; a step is skipped when its output exists. Status: queue_p3_status.json, logs in queue_p3_logs/.
Usage: python queue_p3.py [stage ...]   stages: props copy jitcheck greedy capture  (default: all, in order)
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
LOGS = os.path.join(HERE, "queue_p3_logs"); os.makedirs(LOGS, exist_ok=True)
STATUS = os.path.join(HERE, "queue_p3_status.json")
status = json.load(open(STATUS)) if os.path.exists(STATUS) else {}
STAGES = sys.argv[1:] or ["props", "copy", "jitcheck", "greedy", "capture"]
BASE = {"TMPL30_VER": "_p3", "PROP_RUNS": os.path.join(HERE, "props_runs_h"), "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE, "PYTHONUNBUFFERED": "1"}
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
            step(f"props_k{k}", ["dump_props.py", str(k)], P("props_p3", f"sp{k}_train_all.npz"))
    if stage == "copy":                        # trunk unchanged: reuse the _p2 templates (and their jitter crops / params)
        for src, dst in (("tmpl30_p2", "tmpl30_p3"), ("tmpl30_yolo_p2", "tmpl30_yolo_p3"), ("tmpl30_jit_p2", "tmpl30_jit_p3")):
            for k in K:
                d = P(dst, f"k{k}"); os.makedirs(d, exist_ok=True)
                for f in os.listdir(P(src, f"k{k}")):
                    if (f.startswith("templates") and f.endswith(".pt")) or f.startswith("fit_eval"):
                        if not os.path.exists(os.path.join(d, f)):
                            shutil.copy(P(src, f"k{k}", f), d)
        for f in ("jitter_params.json",):
            if not os.path.exists(P("tmpl30_p3", f)):
                shutil.copy(P("tmpl30_p2", f), P("tmpl30_p3", f))
        status["copy"] = "ok"; json.dump(status, open(STATUS, "w"), indent=1)
    if stage == "jitcheck":                    # jitter fit on the new proposals, for comparison only (not used)
        step("fit_jitter_check", ["fit_jitter.py"], P("queue_p3_logs", "jitter_check", "jitter_params.json"), {"JIT_OUT": P("queue_p3_logs", "jitter_check")})
    if stage == "greedy":
        step("greedy_yolo_jit", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_jit.pt"],
             P("tmpl30_yolo_p3", "results_greedy", "sp4_all_lpy.json"), {**Y, **GREEDY_ENV})
        step("readers_yolo", ["tmpl30_greedy_readers.py", "0,1,2,3,4"], P("tmpl30_yolo_p3", "results_greedy", "sp4_all_lpyd.json"), {**Y, **GREEDY_ENV})
        step("greedy_dino_jit", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_jit.pt"],
             P("tmpl30_jit_p3", "results_greedy", "sp4_all_lp2.json"), {**DJ, **GREEDY_ENV})
        step("greedy_dino_cen", ["tmpl30_greedy_run2.py", "0,1,2,3,4", "--", "--tmpl", "templates_anchor.pt"],
             P("tmpl30_p3", "results_greedy", "sp4_all_lp2.json"), {**DC, **GREEDY_ENV})
    if stage == "capture":
        step("cap_dino_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--tmpl", "templates_anchor.pt"], P("tmpl30_p3", "k0", "capture2_all_templates_anchor.csv"), DC)
        step("cap_dino_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--tmpl", "templates_jit.pt"], P("tmpl30_jit_p3", "k0", "capture2_all_templates_jit.csv"), DJ)
        step("cap_yolo_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--tmpl", "templates_anchor.pt"], P("tmpl30_yolo_p3", "k0", "capture2_all_templates_anchor.csv"), Y)
        step("cap_yolo_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--tmpl", "templates_jit.pt"], P("tmpl30_yolo_p3", "k0", "capture2_all_templates_jit.csv"), Y)
        step("cap_dino_gt", ["tmpl30_capture.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P("tmpl30_p3", "k0", "capture_all_templates_anchor_gtcrop.csv"), DC)
        step("cap_yolo_gt", ["tmpl30_capture.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P("tmpl30_yolo_p3", "k0", "capture_all_templates_anchor_gtcrop.csv"), Y)
json.dump(status, open(STATUS, "w"), indent=1)
print("queue done", flush=True)
