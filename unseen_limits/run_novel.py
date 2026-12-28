"""Queue (resumable, one GPU job at a time) for the unseen-speed-limit study. Start with run_novel.cmd.
Per partition k: train dinov3 B/C, yolococo A/B/C, pixel B/C; then evaluate all of them and the existing all-class
DINOv3 and pixel templates of the family study (reference A). Log: novel.log; status: status.txt."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
PYD = RP.DETECTOR
env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", YOLO_OFFLINE="1", PROP_RUNS=os.path.join(PYD, "props_runs_coco"))
for v in ("NOVEL_STEPS", "NOVEL_RUNS", "NOVEL_EVAL", "TMPL30_TAG", "TMPL30_VER", "LVPCA_FEAT"):
    env.pop(v, None)

def job(args, out):
    if os.path.exists(out):
        return
    t0 = time.time()
    with open(os.path.join(HERE, "novel.log"), "a", encoding="utf-8") as f:
        f.write(f"\n=== {' '.join(args)} {time.strftime('%Y-%m-%d %H:%M:%S')}\n"); f.flush()
        r = subprocess.run([PY, os.path.join(HERE, "novel.py")] + args, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    open(os.path.join(HERE, "status.txt"), "a").write(f"{time.strftime('%m-%d %H:%M')} {' '.join(args)} rc {r.returncode} {time.time()-t0:.0f}s\n")

TRAIN = [("dinov3", "B"), ("dinov3", "C"), ("yolococo", "A"), ("yolococo", "B"), ("yolococo", "C"), ("pixel", "B"), ("pixel", "C")]
for k in range(5):
    for feat, var in TRAIN:
        job(["train", feat, var, str(k)], os.path.join(HERE, "runs", f"{feat}_{var}", f"k{k}", "templates.pt"))
    for feat, var in TRAIN:
        job(["eval", feat, var, str(k)], os.path.join(HERE, "eval", f"{feat}_{var}_k{k}.csv"))
    job(["eval", "dinov3", "A", str(k), os.path.join(PYD, "tmpl30", f"k{k}", "templates.pt")], os.path.join(HERE, "eval", f"dinov3_A_k{k}.csv"))
    job(["eval", "pixel", "A", str(k), os.path.join(PYD, "tmpl30_pixel", f"k{k}", "templates.pt")], os.path.join(HERE, "eval", f"pixel_A_k{k}.csv"))
open(os.path.join(HERE, "status.txt"), "a").write(time.strftime('%m-%d %H:%M') + " all done\n")
