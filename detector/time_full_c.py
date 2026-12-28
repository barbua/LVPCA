"""Per-frame time of the full-image YOLOv8n and YOLOv8s, as time_detectors.py 'full' (paper Table tab:app):
batch 1, fp32, 5 warm-up frames, then all 646 test frames; letterboxed frame on the device before the clock; network + NMS
(NMS forced onto the CPU, as in the paper's harness, whose torchvision was a CPU build); torch.cuda.synchronize().
Both models are timed here in the same environment so their times can be compared.
Usage: python time_full.py yolov8n|yolov8s gpu|cpu SPLITS [--threads 8] [--rep 3]
Writes timing/{model}_{dev}_sp{k}_r{rep}.csv and appends to timing/summary.csv."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, numpy as np, torch
from PIL import Image
V8N = RP.YOLOV8N; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timing_c3", "full"); MC = RP.MC; DATA = RP.IMAGES
a = sys.argv; MODEL, DEV, SPLITS = a[1], a[2], [int(s) for s in a[3].split(",")]
TH = int(a[a.index("--threads") + 1]) if "--threads" in a else None; REP = int(a[a.index("--rep") + 1]) if "--rep" in a else 1
if TH: torch.set_num_threads(TH)
sys.path.insert(0, MC); os.chdir(MC); os.environ.setdefault("YOLO_OFFLINE", "1")
torch.backends.cudnn.benchmark = False
import torchvision
_nms = torchvision.ops.nms
torchvision.ops.nms = lambda b, sc, iou: _nms(b.cpu(), sc.cpu(), iou).to(b.device)
import eval_yolo as EY
from pyramid_ats import load_splits
EY.dev = DEV
def sync():
    if DEV == "cuda": torch.cuda.synchronize()
os.makedirs(os.path.join(OUT, "timing"), exist_ok=True)
for k in SPLITS:
    run = (os.path.join(V8N, "runs", f"yolov8n_sp{k}") if MODEL == "yolov8n" else os.path.join(MC, "runs", "yolov8s0" if k == 0 else f"yolov8s_sp{k}"))
    ck = json.load(open(os.path.join(run, "test_metrics.json")))["checkpoint"]
    ck = ck if os.path.isabs(ck) and os.path.exists(ck) else os.path.join(run, "weights", os.path.basename(ck.replace("\\", "/")))
    m = EY.YoloDet(ck, half=False)
    te = load_splits("mtsd_allsl.json", f"splits/allsl_seed{k}", None, data_root=DATA)[2]
    frames = [np.asarray(Image.open(os.path.join(DATA, "val", it["key"] + ".jpg")).convert("RGB")) for it in te]
    for r in range(1, REP + 1):
        ts = []
        for i, x in enumerate([frames[0]] * 5 + frames):
            xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(DEV).float() / 255.
            sync(); t0 = time.perf_counter(); m.detect(xt); sync(); t = time.perf_counter() - t0
            if i >= 5: ts.append(1000 * t)
        tag = f"{MODEL}_{DEV}{TH or ''}_sp{k}_r{r}"
        np.savetxt(os.path.join(OUT, "timing", tag + ".csv"), np.array(ts), fmt="%.3f")
        with open(os.path.join(OUT, "timing", "summary.csv"), "a") as f:
            f.write(f"{MODEL},{DEV}{TH or ''},{k},{r},{np.mean(ts):.3f},{np.median(ts):.3f},{len(ts)}\n")
        print(tag, f"mean {np.mean(ts):.2f} ms median {np.median(ts):.2f} ms n={len(ts)}", flush=True)
