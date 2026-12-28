"""Second queue of the frozen-COCO-trunk detector: every result of the paper that reads the detector (resumable, one GPU
process at a time). Run after run_coco_detector.py; same environment (TMPL30_VER=_c, PROP_RUNS=props_runs_coco).

  readers    DINOv3 reader on the COCO-trunk templates (tab:ablation)              tmpl30_yolo_c/results_greedy/sp{k}_all_lpyd.json
  centered   centered YOLOv8s templates, 5 partitions + anchor recipe, partition 0  tmpl30_yolo_c/k{k}/templates{,_anchor}.pt
  sign40     speed-limit-40 YOLOv8s row (tab:sign40) on the COCO trunk              fitting/outputs/results/yolop_pca_cnn_bptt.csv
  fam        three-family YOLOv8s rows (tab:families)                               fam_eval/sp{k}_ycnn_c.csv
  notmpl     no-template ablation on the new proposals                              notmpl/results/sp{k}_nt.json
  recon      codes and patches of the transmitted record, partition 0               recon_codes_c.npz
  iters      1..10 and 20 fitting iterations (tab:iters)                            iters/results/sp{k}_s{T}.json
  dinojit    DINOv3 templates (jittered crops refitted to the new proposals), DINOv3 reader   tmpl30_jit_c/results_greedy
  dinocen    DINOv3 centered templates (templates_anchor.pt), DINOv3 reader tmpl30_c/results_greedy
  capture    template capture from proposal windows, partition 0 (tab:capture)      */k0/capture*.csv
  timing     detection time (tab:app), GPU x3 and CPU with 8 threads; last, on an otherwise idle computer   timing_c/
Usage: python run_coco_downstream.py [stage ...]
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, glob, shutil, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
LOGS = os.path.join(HERE, "coco_logs"); os.makedirs(LOGS, exist_ok=True)
P = lambda *a: os.path.join(HERE, *a); K = range(5)
BASE = {"TMPL30_VER": "_c", "PROP_RUNS": P("props_runs_coco"), "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
GE = {"TMPL30_MODES": "all", "TMPL30_TRAIN_MODES": "all"}
Y = {"TMPL30_FEAT": "yolo"}; DC = {"TMPL30_FEAT": "dinov3"}; DJ = {"TMPL30_FEAT": "dinov3", "TMPL30_TAG": "_jit"}
JITARGS = ["--jit", "--pert", "0.3,0.6,0.25", "--tag", "_jit"]


def log_status(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(LOGS, "status2.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name, args, out, env=None, cwd=HERE):
    """Run one script unless `out` exists; out ending in .done is written here on success."""
    if os.path.exists(out):
        return
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "CONDA", "VIRTUAL_ENV", "PYTHON", "TMPL30_", "LVPCA_"))}
    e.update(BASE); e.update(env or {})
    log_status(f"start {name}"); t0 = time.time(); log = os.path.join(LOGS, name + ".log")
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=e)
    tail = [l.strip() for l in open(log, encoding="utf-8", errors="replace") if l.strip() and "Ultralytics" not in l][-1:]
    log_status(f"{name}: rc {r.returncode} {time.time() - t0:.0f}s | {''.join(tail)[-200:]}")
    if r.returncode == 0 and out.endswith(".done"):
        open(out, "w").write("ok")
    if r.returncode != 0 or not os.path.exists(out):
        raise SystemExit(f"failed: {name} (see coco_logs/{name}.log)")


def capture(tag, root, env, anchor):
    if anchor:
        step(f"cap_{tag}_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--tmpl", "templates_anchor.pt"], P(root, "k0", "capture2_all_templates_anchor.csv"), env)
        step(f"cap_{tag}_gt", ["tmpl30_capture.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P(root, "k0", "capture_all_templates_anchor_gtcrop.csv"), env)
    else:
        step(f"cap_{tag}_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--tmpl", "templates_jit.pt"], P(root, "k0", "capture2_all_templates_jit.csv"), env)


ALL = ["readers", "centered", "sign40", "fam", "notmpl", "recon", "iters", "dinojit", "dinocen", "capture", "timing"]
def stage(st):
    if st == "readers":
        step("readers_yd", ["tmpl30_greedy_readers.py", "0,1,2,3,4", "--variants", "yd"], P("tmpl30_yolo_c", "results_greedy", "sp4_all_lpyd.json"), {**Y, **GE})
    if st == "centered":
        for k in K:
            step(f"centered_k{k}", ["tmpl30_train.py", str(k)], P("tmpl30_yolo_c", f"k{k}", "templates.pt"), Y)
        step("anchor_k0", ["tmpl30_train.py", "0", "--pert", "0.3,0.6,0.25", "--tag", "_anchor"], P("tmpl30_yolo_c", "k0", "templates_anchor.pt"), Y)
    if st == "sign40":
        env = {**Y, "LVPCA_DATASET": "sign40", "LVPCA_FEAT": "yolop"}
        for k in K:
            step(f"sign40_k{k}_build", ["build_yolo_feats.py", str(k)], os.path.join(RP.FITTING, "outputs", "splits", f"k{k}", "feat_appearance_yolop.pt"), env, RP.FITTING)
            step(f"sign40_k{k}_cv", ["cv_job.py", str(k), "yolop_pca_cnn_bptt"], os.path.join(LOGS, f"sign40_k{k}_cv.done"), env, RP.FITTING)
    if st == "fam":
        for k in K:
            step(f"fam_ycnn_k{k}", ["fam_eval.py", str(k), "ycnn"], P("fam_eval", f"sp{k}_ycnn_c.csv"), Y)
    if st == "notmpl":
        for k in K:
            step(f"notmpl_k{k}", ["run_notmpl.py", str(k)], P("notmpl", "results", f"sp{k}_nt.json"), Y)
    if st == "recon":
        step("recon_sel", ["recon_sel.py", P("tmpl30_yolo_c", "k0", "greedy_test_all.npz"), P("recon_sel_c.json")], P("recon_sel_c.json"), Y)
        step("recon_codes", ["recon_codes_c.py"], P("recon_codes_c.npz"), Y)
    if st == "iters":
        for T in [20, 5, 3, 1, 2, 4, 10, 6, 7, 8, 9]:
            for k in K:
                for s in ("heldout", "test"):
                    if not os.path.exists(P("iters", "results", f"sp{k}_s{T}.json")):
                        step(f"iters_k{k}_{s}_s{T}", ["iters_greedy.py", str(k), s, "all", "--steps", str(T), "--tmpl", "templates_jit.pt"], P("iters", f"k{k}", f"greedy_{s}_s{T}.npz"), Y)
                step(f"iters_k{k}_eval_s{T}", ["iters_eval.py", str(k), str(T)], P("iters", "results", f"sp{k}_s{T}.json"), Y)
    if st == "dinojit":
        for k in K:
            step(f"dino_jit_k{k}", ["tmpl30_train.py", str(k)] + JITARGS, P("tmpl30_jit_c", f"k{k}", "templates_jit.pt"), DJ)
        for k in K:
            step(f"dino_jit_greedy_k{k}", ["tmpl30_greedy_run2.py", str(k), "--", "--tmpl", "templates_jit.pt"], P("tmpl30_jit_c", "results_greedy", f"sp{k}_all_lp2.json"), {**DJ, **GE})
    if st == "dinocen":
        for k in K:                                # annotation-placed crops: independent of the proposals
            step(f"dino_anchor_k{k}", ["tmpl30_train.py", str(k), "--pert", "0.3,0.6,0.25", "--tag", "_anchor"], P("tmpl30_c", f"k{k}", "templates_anchor.pt"), DC)
        for k in K:
            step(f"dino_cen_greedy_k{k}", ["tmpl30_greedy_run2.py", str(k), "--", "--tmpl", "templates_anchor.pt"], P("tmpl30_c", "results_greedy", f"sp{k}_all_lp2.json"), {**DC, **GE})
    if st == "capture":
        capture("yolo", "tmpl30_yolo_c", Y, True); capture("yolo", "tmpl30_yolo_c", Y, False)
        capture("dino", "tmpl30_c", DC, True); capture("dino", "tmpl30_jit_c", DJ, False)
    if st == "timing":
        for rep in (1, 2, 3):
            os.makedirs(P("timing_c", f"gpu_run{rep}"), exist_ok=True)
            for arm in ("yolo", "dino"):
                for k in K:
                    f = P("timing_c", f"gpu_run{rep}", f"{arm}_gpu_fast_sp{k}.csv")
                    if not os.path.exists(f):
                        done = os.path.join(LOGS, f"time_{arm}_gpu_k{k}_r{rep}.done")
                        step(f"time_{arm}_gpu_k{k}_r{rep}", ["time_detectors.py", arm, str(k), "--fast"], done)
                        shutil.copy(P("timing", f"{arm}_gpu_fast_sp{k}.csv"), f)
        os.makedirs(P("timing_c", "cpu"), exist_ok=True)
        for arm in ("yolo", "dino"):
            for k in K:
                f = P("timing_c", "cpu", f"{arm}_cpu8_fast_sp{k}.csv")
                if not os.path.exists(f):
                    step(f"time_{arm}_cpu_k{k}", ["time_detectors.py", arm, str(k), "--fast", "--cpu", "--threads", "8"], os.path.join(LOGS, f"time_{arm}_cpu_k{k}.done"), {"CUDA_VISIBLE_DEVICES": ""})
                    shutil.copy(P("timing", f"{arm}_cpu8_fast_sp{k}.csv"), f)


FAILED = []
stages = sys.argv[1:] or ALL
assert all(s in ALL for s in stages), stages
for st in stages:                                  # a failed stage is reported and the other stages still run
    try:
        stage(st)
    except SystemExit as ex:
        FAILED.append(st); log_status(f"STAGE {st} STOPPED: {ex}")
log_status("downstream queue: " + ("ALL STAGES DONE" if not FAILED else "finished with FAILED stages: " + ", ".join(FAILED)))
