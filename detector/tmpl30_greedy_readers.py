"""Extra reader variants on the YOLO-template greedy refinements (TMPL30_FEAT=yolo; resumable).

For each split, waits until the main pipeline (tmpl30_greedy_run2.py) has finished it (results_greedy/sp{k}_all_lpy.json
exists), then trains / applies each reader variant on the same aligned RGB patches and evaluates every mode:
  yf   : Reader3 on the detector's own trunk, last 2 trunk layers fine-tuned
  ycf2 : Reader3 on the COCO-pretrained YOLOv8s trunk (layers 0-4), last 2 layers fine-tuned
  yd   : Reader2 (DINOv3 ConvNeXt-L stem..stage 1) trained on these patches (accuracy reference)
Usage: python tmpl30_greedy_readers.py [splits] [--variants yf,ycf2,yd]
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; sys.path.insert(0, HERE)
os.environ["TMPL30_FEAT"] = "yolo"
import tmpl30_common as C
a = sys.argv
splits = [int(s) for s in a[1].split(",")] if len(a) > 1 and not a[1].startswith("--") else [0, 1, 2, 3, 4]
VAR = {"yf": ["--ft", "2"], "ycf2": ["--ft", "2", "--trunk", "coco"], "yd": ["--arch", "dinov3"]}
use = a[a.index("--variants") + 1].split(",") if "--variants" in a else list(VAR)
MODES = os.environ.get("TMPL30_MODES", "N16,N64,N128,all").split(","); RG = os.path.join(HERE, C.ROOT, "results_greedy")


def step(args, out, log):
    if os.path.exists(out):
        return
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    tail = [l for l in open(log, errors="replace") if "operon" not in l and "[sandbox]" not in l][-1:]
    print(f"{' '.join(args)}: rc {r.returncode} {time.time()-t0:.0f}s | {''.join(tail).strip()[-200:]}", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {args}")


for k in splits:
    while not os.path.exists(os.path.join(RG, f"sp{k}_all_lpy.json")):
        time.sleep(60)
    KD = os.path.join(HERE, C.ROOT, f"k{k}"); L = os.path.join(KD, "logs")
    for tag in use:
        step(["tmpl30_reader2.py", str(k), "--tag", tag] + VAR[tag], os.path.join(KD, f"greedy_reader{tag}_log.json"), os.path.join(L, f"reader_{tag}.log"))
        for m in MODES:
            step(["tmpl30_greedy_eval.py", str(k), m, "--lp", tag], os.path.join(RG, f"sp{k}_{m}_lp{tag}.json"), os.path.join(L, f"greedy_eval_{tag}_{m}.log"))
print("all done", flush=True)
