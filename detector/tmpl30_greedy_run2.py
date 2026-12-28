"""Driver for the greedy detector with the stronger RGB reader (one GPU process at a time, resumable).
Per split: greedy refinement (train: N128, all; heldout/test: N16, N64, N128, all; --patches_only) -> aligned RGB patches
(tmpl30_patches.py, CPU) -> tmpl30_reader2.py (train + apply) -> tmpl30_greedy_eval.py --lp 2 per mode.
Usage: python tmpl30_greedy_run2.py [splits, e.g. 1,2,3,4] [-- greedy options]
With TMPL30_FEAT=yolo: outputs under tmpl30_yolo/, reader tag "y" (Reader3 on the frozen YOLO trunk)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; sys.path.insert(0, HERE)
GARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []      # passed to tmpl30_greedy.py (e.g. --tmpl templates_jit.pt --recrop 1)
argv = sys.argv[:sys.argv.index("--")] if "--" in sys.argv else sys.argv
splits = [int(s) for s in argv[1].split(",")] if len(argv) > 1 else [0, 1, 2, 3, 4]
MODES = os.environ.get("TMPL30_MODES", "N16,N64,N128,all").split(",")


def step(args, out, log):
    if os.path.exists(out):
        return
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    tail = [l for l in open(log, errors="replace") if "operon" not in l and "[sandbox]" not in l][-2:]
    print(f"{' '.join(args)}: rc {r.returncode} {time.time()-t0:.0f}s | {''.join(tail).strip()[-250:]}", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {args}")


for k in splits:
    import tmpl30_common as C
    TAG = "y" if C.FEAT == "yolo" else "2"
    KD = os.path.join(HERE, C.ROOT, f"k{k}"); L = os.path.join(KD, "logs"); os.makedirs(L, exist_ok=True)
    jobs = [("train", m) for m in os.environ.get("TMPL30_TRAIN_MODES", "N128,all").split(",")] + [(s, m) for m in MODES for s in ("heldout", "test")]
    for s, m in jobs:
        step(["tmpl30_greedy.py", str(k), s, m, "--patches_only"] + GARGS, os.path.join(KD, f"greedy_{s}_{m}.npz"), os.path.join(L, f"greedy_{s}_{m}.log"))
        step(["tmpl30_patches.py", str(k), s, m], os.path.join(KD, f"greedy_{s}_{m}_rgb.npz"), os.path.join(L, f"patches_{s}_{m}.log"))
    step(["tmpl30_reader2.py", str(k), "--tag", TAG], os.path.join(KD, f"greedy_reader{TAG}_log.json"), os.path.join(L, "reader2.log"))
    for m in MODES:
        step(["tmpl30_greedy_eval.py", str(k), m, "--lp", TAG], os.path.join(HERE, C.ROOT, "results_greedy", f"sp{k}_{m}_lp{TAG}.json"), os.path.join(L, f"greedy_eval2_{m}.log"))
print("all done", flush=True)
