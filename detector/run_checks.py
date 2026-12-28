"""Additional checks (resumable, one GPU process at a time).
 1  the fine-tuned-trunk detector with a reader head on its own frozen trunk, 3 iterations   tmpl30_yolo_t3
 2  main detector with crops and reader patches cut from the 960x1280 frame that YOLOv8s sees, templates and reader unchanged   tmpl30_yolo_f0
 3  the same with the templates and the reader retrained on crops of that frame        tmpl30_yolo_f1
Usage: python run_checks.py [filter ...]"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, shutil, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); UP = FR = HERE; PY = sys.executable
J = os.path.join; L = J(HERE, "coco_logs"); K = range(5); FAILED = []
COCO = J(HERE, "props_runs_coco"); TUNED = J(UP, "props_runs_h")
def say(m):
    m = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(m, flush=True)
    with open(J(L, "status_checks.txt"), "a", encoding="utf-8") as f: f.write(m + "\n")
def step(name, args, out, home, ver, prop=None, extra=None):
    if os.path.exists(out): return
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "CONDA", "VIRTUAL_ENV", "PYTHON", "TMPL30_", "LVPCA_", "PROP_"))}
    e.update({"TMPL30_FEAT": "yolo", "TMPL30_VER": ver, "YOLO_OFFLINE": "1", "TMPL30_HOME": home, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "TMPL30_MODES": "all", "TMPL30_TRAIN_MODES": "all"})
    if prop: e["PROP_RUNS"] = prop
    if ver.startswith("_f"): e["TMPL30_FRAME"] = "1"     # crops from the 960x1280 frame
    e.update(extra or {}); t = time.time()
    with open(J(L, f"chk_{name}.log"), "w", encoding="utf-8") as f: r = subprocess.run([PY] + args, cwd=home, env=e, stdout=f, stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and os.path.exists(out); say(f"{name}: {'ok' if ok else 'FAILED'} {time.time() - t:.0f}s")
    if not ok: raise RuntimeError(name)
def cp(a, b):
    os.makedirs(os.path.dirname(b), exist_ok=True)
    if not os.path.exists(b): shutil.copy(a, b + ".tmp"); os.replace(b + ".tmp", b)
def detect(nm, k, home, root, ver, prop, readers):
    """3-iteration refinement of held-out and test images, saved readers, evaluation."""
    D = J(home, root, f"k{k}")
    for s in ("heldout", "test"):
        step(f"{nm}_greedy_{s}_k{k}", ["tmpl30_greedy.py", str(k), s, "all", "--patches_only", "--steps", "3", "--tmpl", "templates_jit.pt"], J(D, f"greedy_{s}_all.npz"), home, ver, prop)
        step(f"{nm}_patches_{s}_k{k}", ["tmpl30_patches.py", str(k), s, "all"], J(D, f"greedy_{s}_all_rgb.npz"), home, ver, prop)
    for t in readers:
        step(f"{nm}_apply_{t}_k{k}", ["apply_reader_checks.py", str(k), t], J(D, f"greedy_test_all_lp{t}.npz"), home, ver, prop)
        step(f"{nm}_eval_{t}_k{k}", ["tmpl30_greedy_eval.py", str(k), "all", "--lp", t], J(home, root, "results_greedy", f"sp{k}_all_lp{t}.json"), home, ver, prop)
def tuned(k):
    for s in ("heldout", "test"): cp(J(UP, "props_p3", f"sp{k}_{s}_all.npz"), J(HERE, "props_t3", f"sp{k}_{s}_all.npz"))
    for f in ("templates_jit.pt", "greedy_readery.pt", "greedy_readerycf2.pt"): cp(J(UP, "tmpl30_yolo_p4", f"k{k}", f), J(HERE, "tmpl30_yolo_t3", f"k{k}", f))
    detect("tuned", k, HERE, "tmpl30_yolo_t3", "_t3", TUNED, ["ycf2", "y"])
def frame0(k):
    for s in ("heldout", "test"): cp(J(HERE, "props_c", f"sp{k}_{s}_all.npz"), J(FR, "props_f0", f"sp{k}_{s}_all.npz"))
    for f in ("templates_jit.pt", "greedy_readerycf2.pt"): cp(J(HERE, "tmpl30_yolo_c", f"k{k}", f), J(FR, "tmpl30_yolo_f0", f"k{k}", f))
    detect("frame0", k, FR, "tmpl30_yolo_f0", "_f0", COCO, ["ycf2"])
def frame_crops():
    cp(J(HERE, "tmpl30_c", "jitter_params.json"), J(FR, "tmpl30_f1", "jitter_params.json"))
    step("frame_gtcrops", ["tmpl30_crops.py"], J(FR, "tmpl30_frame", "gt_crops_train.npz"), FR, "_f1", COCO)
    step("frame_jitcrops", ["tmpl30_jitcrops.py"], J(FR, "tmpl30_f1", "jit_crops_val.npz"), FR, "_f1", COCO)
def frame1(k):
    D = J(FR, "tmpl30_yolo_f1", f"k{k}"); T = J(FR, "tmpl30_yolo_f1t", f"k{k}")
    step(f"frame1_templates_k{k}", ["tmpl30_train.py", str(k), "--jit", "--pert", "0.3,0.6,0.25", "--tag", "_jit"], J(D, "templates_jit.pt"), FR, "_f1", COCO)
    # reader: trained, as the main detector's, on the 20-iteration refinements of the training images (folder _f1t)
    cp(J(HERE, "props_c", f"sp{k}_train_all.npz"), J(FR, "props_f1t", f"sp{k}_train_all.npz")); cp(J(D, "templates_jit.pt"), J(T, "templates_jit.pt"))
    step(f"frame1_greedy_train_k{k}", ["tmpl30_greedy.py", str(k), "train", "all", "--patches_only", "--tmpl", "templates_jit.pt"], J(T, "greedy_train_all.npz"), FR, "_f1t", COCO)
    step(f"frame1_patches_train_k{k}", ["tmpl30_patches.py", str(k), "train", "all"], J(T, "greedy_train_all_rgb.npz"), FR, "_f1t", COCO)
    step(f"frame1_reader_k{k}", ["tmpl30_reader2.py", str(k), "--tag", "ycf2", "--ft", "2", "--trunk", "coco"], J(T, "greedy_readerycf2_log.json"), FR, "_f1t", COCO)
    cp(J(T, "greedy_readerycf2.pt"), J(D, "greedy_readerycf2.pt"))
    for s in ("heldout", "test"): cp(J(HERE, "props_c", f"sp{k}_{s}_all.npz"), J(FR, "props_f1", f"sp{k}_{s}_all.npz"))
    detect("frame1", k, FR, "tmpl30_yolo_f1", "_f1", COCO, ["ycf2"])
JOBS = [(f"frame0 k{k}", lambda k=k: frame0(k)) for k in K] + [(f"tuned k{k}", lambda k=k: tuned(k)) for k in K] + [("framecrops", frame_crops)] + [(f"frame1 k{k}", lambda k=k: frame1(k)) for k in K]
only = sys.argv[1:]
if __name__ == "__main__":
    for nm, f in JOBS:
        if only and not any(o in nm for o in only): continue
        try: f()
        except Exception as ex: FAILED.append(nm); say(f"JOB {nm} STOPPED: {ex!r}")
    say("CHECKS " + ("ALL DONE" if not FAILED else "FAILED: " + ", ".join(FAILED)))
