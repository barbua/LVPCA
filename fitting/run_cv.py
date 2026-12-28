"""Run CV jobs over splits with a dependency-aware queue:
    python run_cv.py [--splits 0,1,2,3,4] [--jobs all|j1,j2] [--workers 3] [--smoke]
Each (split, job) runs as `python cv_job.py SPLIT JOB` (resumable: finished jobs exit immediately).
Logs: outputs/splits/k{k}/logs/{job}.log; status: outputs/splits/run_cv_status{_smoke}.json."""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from methods import JOBS
import splits

# long jobs first so the tail of the queue is short
PRIORITY = ["pix_proj_cnn_crbp", "pix_proj_cnn_rbp", "pix_pred_cnn_crbp", "pix_pred_cnn_rbp", "feat_ae_cnn_bptt",
            "pix_proj_cnn_bptt", "pix_pred_cnn_bptt", "feat_pca_cnn_bptt", "pix_pred_cnn_bptt_lr1e-4"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="0,1,2,3,4"); ap.add_argument("--jobs", default="all")
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--adopt", action="store_true",
                    help="treat jobs marked 'running' in the previous status file as still running (started by an earlier "
                         "runner); they count against --workers and are marked done when their result rows exist")
    a = ap.parse_args(argv)
    ks = [int(x) for x in a.splits.split(",")]
    jobs = list(JOBS) if a.jobs == "all" else a.jobs.split(",")
    order = sorted(jobs, key=lambda j: (PRIORITY.index(j) if j in PRIORITY else len(PRIORITY), list(JOBS).index(j)))
    todo = [(k, j) for k in ks for j in order]
    state = {f"{k}:{j}": "pending" for k, j in todo}
    sfx = "_smoke" if a.smoke else ""
    status_f = os.path.join(splits.ROOT, f"run_cv_status{sfx}.json")
    env = dict(os.environ, PYTHONPATH=HERE)
    running = {}; t0 = time.time(); adopted = {}
    if a.adopt and os.path.exists(status_f):
        old = json.load(open(status_f))["state"]
        for key, v in old.items():
            if v == "running" and key in state:
                k, j = key.split(":", 1); state[key] = "running"
                adopted[key] = (int(k), j, os.path.join(splits.split_dir(int(k)), "logs", f"{j}{sfx}.log"), time.time())
    import results
    while True:
        for key, (p, fh, ts) in list(running.items()):
            if p.poll() is not None:
                fh.close(); state[key] = "done" if p.returncode == 0 else f"failed({p.returncode})"
                state[key + "_sec"] = round(time.time() - ts); del running[key]
        for key, (k, j, logf, ts) in list(adopted.items()):
            if all(results.done(m, k, k) for m in JOBS[j]["methods"]):
                state[key] = "done"; state[key + "_sec"] = round(time.time() - ts); del adopted[key]
            elif os.path.exists(logf) and ("Traceback" in open(logf, errors="ignore").read()[-5000:]
                                         or time.time() - os.path.getmtime(logf) > 90 * 60):
                state[key] = "failed(adopted)"; del adopted[key]
        for k, j in todo:
            key = f"{k}:{j}"
            if state[key] != "pending":
                continue
            dst = [state[f"{k}:{d}"] if f"{k}:{d}" in state else "done" for d in JOBS[j]["deps"]]
            if any(s.startswith("failed") or s == "blocked" for s in dst):
                state[key] = "blocked"; continue
            if len(running) + len(adopted) < a.workers and all(s == "done" for s in dst):
                ld = os.path.join(splits.split_dir(k), "logs"); os.makedirs(ld, exist_ok=True)
                fh = open(os.path.join(ld, f"{j}{sfx}.log"), "a")
                cmd = [sys.executable, os.path.join(HERE, "cv_job.py"), str(k), j] + (["--smoke"] if a.smoke else [])
                running[key] = (subprocess.Popen(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT), fh, time.time())
                state[key] = "running"
        json.dump(dict(elapsed_sec=round(time.time() - t0), state=state), open(status_f, "w"), indent=0)
        if not running and not adopted and not any(v == "pending" for v in state.values()):
            break
        time.sleep(10)
    n = {s: sum(1 for k, v in state.items() if not k.endswith("_sec") and v.split("(")[0] == s) for s in ("done", "failed", "blocked")}
    print(f"finished in {time.time() - t0:.0f}s: {n}")


if __name__ == "__main__":
    main()
