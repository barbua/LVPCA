"""Three fitting iterations as the detector's setting: every table and figure input of the paper at 3 iterations (resumable),
then the detection times (run_retime3.py). Outputs under tmpl30_{yolo,jit,}_c3 (TMPL30_VER=_c3); templates and readers are
those of the _c run (templates trained with BPTT over 10 steps; readers trained on 20-iteration refinements)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, shutil, time, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; P = lambda *a: os.path.join(HERE, *a); L = P("coco_logs"); K = range(5); FAILED = []
BASE = {"TMPL30_VER": "_c3", "PROP_RUNS": P("props_runs_coco"), "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
Y = {"TMPL30_FEAT": "yolo"}; DC = {"TMPL30_FEAT": "dinov3"}; DJ = {"TMPL30_FEAT": "dinov3", "TMPL30_TAG": "_jit"}
def say(m):
    m = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(m, flush=True)
    with open(os.path.join(L, "status_t3.txt"), "a", encoding="utf-8") as f: f.write(m + "\n")
def step(name, args, out, env):
    if os.path.exists(out): return
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "CONDA", "VIRTUAL_ENV", "PYTHON", "TMPL30_", "LVPCA_"))}; e.update(BASE); e.update(env); t = time.time(); log = os.path.join(L, f"t3_{name}.log")
    with open(log, "w", encoding="utf-8") as f: r = subprocess.run([PY] + args, cwd=HERE, env=e, stdout=f, stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and os.path.exists(out); say(f"{name}: {'ok' if ok else 'FAILED'} {time.time() - t:.0f}s")
    if not ok: raise RuntimeError(name)
def cp(a, b):
    os.makedirs(os.path.dirname(b), exist_ok=True)
    if not os.path.exists(b): shutil.copy(a, b + ".tmp"); os.replace(b + ".tmp", b)
def prepare():
    for k in K:
        for s in ("train", "heldout", "test"):
            if s != "train": cp(P("props_c", f"sp{k}_{s}_all.npz"), P("props_c3", f"sp{k}_{s}_all.npz"))
        a, b = P("tmpl30_yolo_c", f"k{k}"), P("tmpl30_yolo_c3", f"k{k}")
        for f in ("templates_jit.pt", "greedy_readery.pt", "greedy_readeryd.pt", "greedy_readerycf2.pt"): cp(os.path.join(a, f), os.path.join(b, f))
        for s in ("heldout", "test"):
            for x in ("", "_rgb", "_lpycf2"): cp(P("iters", f"k{k}", f"greedy_{s}_s3{x}.npz"), os.path.join(b, f"greedy_{s}_all{x}.npz"))
        for r, t in (("tmpl30_jit", "templates_jit.pt"), ("tmpl30", "templates_anchor.pt")):
            for f in (t, "greedy_reader2.pt"): cp(P(r + "_c", f"k{k}", f), P(r + "_c3", f"k{k}", f))
    cp(P("tmpl30_yolo_c", "k0", "templates_anchor.pt"), P("tmpl30_yolo_c3", "k0", "templates_anchor.pt"))
def ev(k, root, tag, env): step(f"eval_{root}_{tag}_k{k}", ["tmpl30_greedy_eval.py", str(k), "all", "--lp", tag], P(root, "results_greedy", f"sp{k}_all_lp{tag}.json"), env)
def yolo(k):
    ev(k, "tmpl30_yolo_c3", "ycf2", Y)
    for t in ("y", "yd"): step(f"apply_{t}_k{k}", ["apply_reader_c3.py", str(k), t], P("tmpl30_yolo_c3", f"k{k}", f"greedy_test_all_lp{t}.npz"), Y); ev(k, "tmpl30_yolo_c3", t, Y)
def dino(k, root, tmpl, env):
    for s in ("heldout", "test"):
        step(f"{root}_greedy_{s}_k{k}", ["tmpl30_greedy.py", str(k), s, "all", "--patches_only", "--steps", "3", "--tmpl", tmpl], P(root, f"k{k}", f"greedy_{s}_all.npz"), env)
        step(f"{root}_patches_{s}_k{k}", ["tmpl30_patches.py", str(k), s, "all"], P(root, f"k{k}", f"greedy_{s}_all_rgb.npz"), env)
    step(f"{root}_apply_k{k}", ["apply_reader_c3.py", str(k), "2"], P(root, f"k{k}", "greedy_test_all_lp2.npz"), env); ev(k, root, "2", env)
def capture():
    for nm, root, env in (("yolo", "tmpl30_yolo_c3", Y), ("dino", "tmpl30_c3", DC)):
        step(f"cap_{nm}_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--steps", "3", "--tmpl", "templates_anchor.pt"], P(root, "k0", "capture2_all_templates_anchor.csv"), env)
        step(f"cap_{nm}_gt", ["tmpl30_capture_t3.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P(root, "k0", "capture_all_templates_anchor_gtcrop.csv"), env)
    for nm, root, env in (("yolo", "tmpl30_yolo_c3", Y), ("dino", "tmpl30_jit_c3", DJ)):
        step(f"cap_{nm}_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--steps", "3", "--tmpl", "templates_jit.pt"], P(root, "k0", "capture2_all_templates_jit.csv"), env)
def recon():
    step("recon_sel", ["recon_sel.py", P("tmpl30_yolo_c3", "k0", "greedy_test_all.npz"), P("recon_sel_c3.json")], P("recon_sel_c3.json"), Y); step("recon_codes", ["recon_codes_c3.py"], P("recon_codes_c3.npz"), Y)
JOBS = [("prepare", prepare)] + [(f"yolo k{k}", lambda k=k: yolo(k)) for k in K] + [("capture", capture), ("recon", recon)] + [(f"dino jittered k{k}", lambda k=k: dino(k, "tmpl30_jit_c3", "templates_jit.pt", DJ)) for k in K] + [(f"dino centered k{k}", lambda k=k: dino(k, "tmpl30_c3", "templates_anchor.pt", DC)) for k in K]
only = sys.argv[1:]
for nm, f in JOBS:
    if only and not any(o in nm for o in only): continue
    try: f()
    except Exception as ex: FAILED.append(nm); say(f"JOB {nm} STOPPED: {ex!r}")
say("THREE-ITERATION RESULTS " + ("ALL DONE" if not FAILED else "FAILED: " + ", ".join(FAILED)))
if not only: raise SystemExit(subprocess.run([PY, P("run_retime3.py")], cwd=HERE).returncode)
