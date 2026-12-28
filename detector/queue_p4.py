"""Queue (resumable) of the detector whose trunk is fine-tuned on the signs (row "Fine-tuned with the proposal heads" of Table 4):
everything that reads YOLOv8s features, on that trunk. Run train_props.py, train_heads.py, queue_p2.py props jitter and queue_p3.py props first.
Usage: python queue_p4.py STAGE [--workers N]   STAGE in templates detector capture fam
Env for every step: TMPL30_VER=_p4, PROP_RUNS=props_runs_h, TMPL30_FEAT=yolo, YOLO_OFFLINE=1, TMPL30_HOME=here.
Logs: queue_p4_logs/<step>.log; status: queue_p4_logs/status.txt (one line per finished step).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, time, json, subprocess, threading, queue
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
PYD = RP.DETECTOR
LOGS = os.path.join(HERE, "queue_p4_logs"); os.makedirs(LOGS, exist_ok=True); lk = threading.Lock()
BASE = {"TMPL30_VER": "_p4", "PROP_RUNS": os.path.join(PYD, "props_runs_h"), "TMPL30_FEAT": "yolo", "YOLO_OFFLINE": "1", "TMPL30_HOME": HERE, "PYTHONUNBUFFERED": "1"}
P = lambda *a: os.path.join(HERE, *a)


def step(name, args, out, env=None, cwd=HERE):
    if out and os.path.exists(out):
        return True
    e = dict(os.environ); e.pop("PYTHONSAFEPATH", None)
    for k_ in ("TMPL30_TAG", "TMPL30_MODES", "TMPL30_TRAIN_MODES", "LVPCA_FEAT", "LVPCA_DATASET", "LVPCA_SPLIT"):
        e.pop(k_, None)
    e.update(BASE); e.update(env or {}); t0 = time.time(); log = os.path.join(LOGS, name + ".log")
    with open(log, "w") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=e)
    tail = [l.strip() for l in open(log, errors="replace") if l.strip() and "operon" not in l and "sandbox" not in l and "Ultralytics" not in l][-1:]
    with lk:
        open(os.path.join(LOGS, "status.txt"), "a").write(time.strftime("%H:%M:%S ") + f"{name}: rc {r.returncode} {time.time()-t0:.0f}s | {''.join(tail)[-200:]}\n")
    return r.returncode == 0


def run_parallel(jobs, workers):
    qq = queue.Queue(); [qq.put(j) for j in jobs]; fails = []
    def w():
        while True:
            try:
                j = qq.get_nowait()
            except queue.Empty:
                return
            if not step(*j):
                fails.append(j[0])
    th = [threading.Thread(target=w) for _ in range(workers)]; [t.start() for t in th]; [t.join() for t in th]
    return fails


if __name__ == "__main__":
    import shutil                              # the proposals of queue_p3 and the jittered crops of queue_p2
    os.makedirs(P("tmpl30_p4"), exist_ok=True); os.makedirs(P("props_p4"), exist_ok=True)
    for src, dst in [(P("tmpl30_p2", f), P("tmpl30_p4", f)) for f in ("jitter_params.json", "jit_crops_train.npz", "jit_crops_val.npz")] + [(P("props_p3", f), P("props_p4", f)) for f in os.listdir(P("props_p3"))]:
        if not os.path.exists(dst): shutil.copy(src, dst)
    a = sys.argv; stage = a[1]; W = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    if stage == "templates":
        jobs = [(f"yolo_jit_k{k}", ["tmpl30_train.py", str(k), "--jit", "--pert", "0.3,0.6,0.25", "--tag", "_jit"], P("tmpl30_yolo_p4", f"k{k}", "templates_jit.pt")) for k in range(5)]
        jobs += [(f"yolo_cen_k{k}", ["tmpl30_train.py", str(k)], P("tmpl30_yolo_p4", f"k{k}", "templates.pt")) for k in range(5)]
        jobs += [("yolo_anchor_k0", ["tmpl30_train.py", "0", "--pert", "0.3,0.6,0.25", "--tag", "_anchor"], P("tmpl30_yolo_p4", "k0", "templates_anchor.pt"))]
        fails = run_parallel(jobs, W)
    if stage == "detector":                    # greedy (top-300, all modes) + patches + reader y, in two split groups, plus readers yf/ycf2/yd
        GE = {"TMPL30_MODES": "all", "TMPL30_TRAIN_MODES": "all"}
        jobs = [(f"greedy_run2_{g.replace(',', '')}", ["tmpl30_greedy_run2.py", g, "--", "--tmpl", "templates_jit.pt"],
                 P("tmpl30_yolo_p4", "results_greedy", f"sp{g[-1]}_all_lpy.json"), GE) for g in ("0,1,2", "3,4")]
        jobs += [("readers_yolo", ["tmpl30_greedy_readers.py", "0,1,2,3,4"], P("tmpl30_yolo_p4", "results_greedy", "sp4_all_lpyd.json"), GE)]
        fails = run_parallel(jobs, 3)
    if stage == "capture":                     # tab:capture YOLOv8s rows, partition 0
        jobs = [("cap_yolo_cen", ["tmpl30_capture2.py", "0", "all", "--recrop", "0,2", "--tmpl", "templates_anchor.pt"], P("tmpl30_yolo_p4", "k0", "capture2_all_templates_anchor.csv")),
                ("cap_yolo_jit", ["tmpl30_capture2.py", "0", "all", "--recrop", "0", "--tmpl", "templates_jit.pt"], P("tmpl30_yolo_p4", "k0", "capture2_all_templates_jit.csv")),
                ("cap_yolo_gt", ["tmpl30_capture.py", "0", "all", "--crop", "gt", "--tmpl", "templates_anchor.pt"], P("tmpl30_yolo_p4", "k0", "capture_all_templates_anchor_gtcrop.csv"))]
        fails = run_parallel(jobs, W)
    if stage == "sign40":                      # speed-limit-40 YOLOv8s CNN BPTT row on the p3 trunk (LVPCA_FEAT=yolop)
        LV = RP.FITTING; fails = []
        def chain(k):
            env = {"LVPCA_DATASET": "sign40", "LVPCA_FEAT": "yolop"}
            ok = step(f"sign40_k{k}_build", ["build_yolo_feats.py", str(k)], os.path.join(LV, "outputs", "splits", f"k{k}", "feat_appearance_yolop.pt"), env, LV)
            ok = ok and step(f"sign40_k{k}_cv", ["cv_job.py", str(k), "yolop_pca_cnn_bptt"], P("queue_p4_logs", f"sign40_k{k}_cv.done"), env, LV)
            if ok:
                open(P("queue_p4_logs", f"sign40_k{k}_cv.done"), "w").write("ok")
            else:
                fails.append(k)
        qq = queue.Queue(); [qq.put(k) for k in range(5)]
        def w():
            while True:
                try:
                    k = qq.get_nowait()
                except queue.Empty:
                    return
                chain(k)
        th = [threading.Thread(target=w) for _ in range(W)]; [x.start() for x in th]; [x.join() for x in th]
    if stage == "fam":                         # three-family YOLOv8s CNN rows with the p3-trunk centered templates
        jobs = [(f"fam_ycnn_k{k}", ["fam_eval.py", str(k), "ycnn"], P("fam_eval", f"sp{k}_ycnn_p4.csv")) for k in range(5)]
        fails = run_parallel(jobs, W)
    open(os.path.join(LOGS, "status.txt"), "a").write(time.strftime("%H:%M:%S ") + f"stage {stage} done; failed: {fails}\n")
