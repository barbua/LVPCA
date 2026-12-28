"""Driver for the no-template ablation (resumable). Usage: python run_notmpl.py [splits]  (outputs and log under ./notmpl)
Per partition: notmpl.py (windows + 64x64 patches), native_reader.py --tag nt --src notmpl --out notmpl (ycf2 recipe),
notmpl_eval.py; the train patches are deleted afterwards."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; OUT = os.path.join(os.getcwd(), "notmpl"); os.makedirs(OUT, exist_ok=True)
splits = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
LOG = open(os.path.join(OUT, "run_notmpl.log"), "a", buffering=1)
def run(args, logf):
    t0 = time.time()
    with open(logf, "a") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=os.getcwd(), env=dict(os.environ, PYTHONUNBUFFERED="1"))
    tail = [l.strip() for l in open(logf, errors="replace") if l.strip() and "operon" not in l and "sandbox" not in l and "Ultralytics" not in l][-1:]
    LOG.write(time.strftime("%H:%M:%S ") + f"{os.path.basename(args[0])} {' '.join(args[1:3])}: rc {r.returncode} {time.time()-t0:.0f}s | {''.join(tail)[-200:]}\n")
    if r.returncode:
        raise SystemExit("failed")
for k in splits:
    kd = os.path.join(OUT, f"k{k}"); os.makedirs(os.path.join(kd, "logs"), exist_ok=True)
    if os.path.exists(os.path.join(OUT, "results", f"sp{k}_nt.json")):
        continue
    run([os.path.join(HERE, "notmpl.py"), str(k)], os.path.join(kd, "logs", "greedy.log"))
    if not os.path.exists(os.path.join(kd, "greedy_test_all_lpnt.npz")):
        run([os.path.join(HERE, "native_reader.py"), str(k), "--tag", "nt", "--size", "64", "--up", "2", "--src", OUT, "--out", OUT], os.path.join(kd, "logs", "reader.log"))
    run([os.path.join(HERE, "notmpl_eval.py"), str(k)], os.path.join(kd, "logs", "eval.log"))
    tr = os.path.join(kd, "greedy_train_all_rgb.npz")
    if os.path.exists(tr):
        os.remove(tr)
LOG.write(time.strftime("%H:%M:%S ") + "all done\n")
