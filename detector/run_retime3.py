"""Detection times of tab:app, all detectors in one session on an idle computer (resumable). GPU: three passes over
YOLOv8s, YOLOv8n, YOLOv8s templates and DINOv3 templates, five partitions each; CPU: one pass, 8 threads. A pause before
every run lets the laptop cool down. Writes timing_c3/gpu_run{1,2,3}/, timing_c3/cpu/ and timing_c3/full/timing/."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda *a: os.path.join(HERE, *a); L = P("coco_logs", "retime3"); os.makedirs(L, exist_ok=True)
BASE = {"TMPL30_VER": "_c3", "TMPL30_STEPS": "3", "PROP_RUNS": P("props_runs_coco"), "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
FAIL = []
import ctypes
class _P(ctypes.Structure): _fields_ = [("ac", ctypes.c_byte), ("bf", ctypes.c_byte), ("pct", ctypes.c_byte), ("saver", ctypes.c_byte), ("a", ctypes.c_ulong), ("b", ctypes.c_ulong)]
def power():
    p = _P(); ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)); return p.ac, p.saver
ac, saver = power(); print(f"power: {'plugged in' if ac == 1 else 'ON BATTERY'}, battery saver {'ON' if saver == 1 else 'off'}", flush=True)
if ac != 1 or saver == 1: raise SystemExit("Not started: plug the laptop in and switch battery saver off, then run this file again.")
def say(m):
    m = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(m, flush=True); open(os.path.join(L, "status3.txt"), "a", encoding="utf-8").write(m + "\n")
def run(name, args, src, dst, cpu):
    if os.path.exists(dst): return
    if power()[0] != 1: say("STOPPED: the laptop went on battery"); raise SystemExit(1)
    time.sleep(20); e = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "CONDA", "VIRTUAL_ENV", "PYTHON", "TMPL30_", "LVPCA_"))}; e.update(BASE)
    if cpu: e["CUDA_VISIBLE_DEVICES"] = ""
    t = time.time()
    with open(os.path.join(L, name + ".log"), "w", encoding="utf-8") as f: r = subprocess.run([sys.executable] + args, cwd=HERE, env=e, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode or not os.path.exists(src): FAIL.append(name); say(f"{name} FAILED"); return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src != dst: shutil.copy(src, dst)
    ms = None
    if name.startswith("yolov8n_gpu"):
        v = [float(x) for x in open(dst)]; ms = sum(v) / len(v)
    say(f"{name}: ok {time.time() - t:.0f}s" + (f", {ms:.1f} ms per frame" if ms else ""))
    if ms and ms > 9:                                    # 6.2 ms when first measured: the GPU is not at full speed now
        shutil.move(dst, dst + ".slow"); say("STOPPED: the GPU is running slowly (YOLOv8n takes about 6 ms at full speed). Close other programs, set the Windows power mode to Best performance, and run this file again."); raise SystemExit(1)
for rep in (1, 2, 3):
    for k in range(5):
        for m in ("yolov8n", "yolov8s"):
            d = P("timing_c3", f"gpu_run{rep}", f"{m}_sp{k}.csv"); run(f"{m}_gpu_k{k}_r{rep}", ["time_full_c.py", m, "cuda", str(k)], P("timing_c3", "full", "timing", f"{m}_cuda_sp{k}_r1.csv"), d, False)
        for a in ("yolo", "dino"): run(f"{a}_gpu_k{k}_r{rep}", ["time_detectors.py", a, str(k), "--fast"], P("timing", f"{a}_gpu_fast_sp{k}.csv"), P("timing_c3", f"gpu_run{rep}", f"{a}_gpu_fast_sp{k}.csv"), False)
for k in range(5):
    for m in ("yolov8s", "yolov8n"): run(f"{m}_cpu_k{k}", ["time_full_c.py", m, "cpu", str(k), "--threads", "8"], P("timing_c3", "full", "timing", f"{m}_cpu8_sp{k}_r1.csv"), P("timing_c3", "cpu", f"{m}_sp{k}.csv"), True)
    for a in ("yolo", "dino"): run(f"{a}_cpu_k{k}", ["time_detectors.py", a, str(k), "--fast", "--cpu", "--threads", "8"], P("timing", f"{a}_cpu8_fast_sp{k}.csv"), P("timing_c3", "cpu", f"{a}_cpu8_fast_sp{k}.csv"), True)
say("RETIMING " + ("ALL DONE" if not FAIL else "FAILED: " + ", ".join(FAIL)))
