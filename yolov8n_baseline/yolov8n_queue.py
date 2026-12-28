"""YOLOv8n full-image baseline for the Sensors paper, same recipe and protocol as the YOLOv8s baseline
(mclvs/: train_yolo.py, yolo_data.py, eval_yolo.py), on the five detection partitions splits/allsl_seed{k}.

Recipe (as train_yolo.py for YOLOv8s): COCO-pretrained yolov8n.pt, Ultralytics defaults except imgsz 1280, 150 epochs,
batch 8, fliplr 0, SGD lr0 0.01 momentum 0.937, save_period 10, amp, seed 0. Data (as yolo_data.py): letterboxed
960x1280 images, labels `class cx cy w h`, ignore regions filled with the image's per-channel mean (lossless PNG).
Instead of one copy per partition, one image/label folder holds all 4368 training-split images and each partition
has train/held-out list files. Evaluation: eval_yolo.evaluate_yolo_run (held-out checkpoint selection, held-out tau,
one test pass, timing at batch 1).

Usage:
  python yolov8n_queue.py  -> outputs in this folder: data/, runs/yolov8n_sp{k}/, queue.log, status.json
Resumable: a partition with test_metrics.json is skipped; an unfinished training resumes from weights/last.pt."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time, traceback
OUT = os.path.dirname(os.path.abspath(__file__))
MC = RP.MC
DATA = RP.IMAGES
W8N = os.path.join(OUT, "weights", "yolov8n.pt")
H, W = 960, 1280
sys.path.insert(0, MC); os.chdir(MC)


def status(**kw):
    p = os.path.join(OUT, "status.json")
    s = json.load(open(p)) if os.path.exists(p) else {}
    s.update(kw, time=time.strftime("%Y-%m-%d %H:%M:%S")); json.dump(s, open(p, "w"), indent=1)
    print(time.strftime("%H:%M:%S"), kw, flush=True)


def build_data():
    import numpy as np, shutil
    from PIL import Image
    from pyramid_ats import load_splits
    D = os.path.join(OUT, "data"); img_d = os.path.join(D, "images", "all"); lab_d = os.path.join(D, "labels", "all")
    T = json.load(open("det_targets_allsl.json"))["train"]
    classes = json.load(open("mtsd_allsl.json"))["meta"]["classes"]
    names = {i: c for i, c in enumerate(classes[1:])}
    done = os.path.join(D, "done.json")
    if not os.path.exists(done) or json.load(open(done)).get("images", 0) < len(T):
        os.makedirs(img_d, exist_ok=True); os.makedirs(lab_d, exist_ok=True)
        n_f = 0
        for k, t in T.items():
            src = os.path.join(DATA, "train", k + ".jpg")
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            lines = []
            for y0, x0, y1, x1, c in t["gt"]:
                x0, x1 = max(0.0, x0), min(W, x1); y0, y1 = max(0.0, y0), min(H, y1)
                lines.append(f"{int(c) - 1} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            open(os.path.join(lab_d, k + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
            if t["ignore"]:
                im = np.asarray(Image.open(src).convert("RGB")).copy(); assert im.shape[:2] == (H, W), k
                mean = im.reshape(-1, 3).mean(0)
                for y0, x0, y1, x1 in np.round(np.array(t["ignore"], dtype=float)).astype(int).tolist():
                    im[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = mean
                Image.fromarray(im).save(os.path.join(img_d, k + ".png")); n_f += 1
            else:
                dst = os.path.join(img_d, k + ".jpg")
                if not os.path.exists(dst):
                    try: os.link(src, dst)
                    except OSError: shutil.copyfile(src, dst)
        json.dump({"filled": n_f, "images": len(os.listdir(img_d))}, open(done, "w"))
    for k in range(5):
        sp = f"splits/allsl_seed{k}"; d = os.path.join(D, f"sp{k}"); os.makedirs(d, exist_ok=True)
        tr, ho, _ = load_splits("mtsd_allsl.json", sp, data_root=DATA)
        def path(key):
            p = os.path.join(img_d, key + ".png")
            return p if os.path.exists(p) else os.path.join(img_d, key + ".jpg")
        for nm, items in (("train", tr), ("heldout", ho)):
            open(os.path.join(d, nm + ".txt"), "w").write("\n".join(path(it["key"]) for it in items) + "\n")
        with open(os.path.join(d, "allsl.yaml"), "w") as f:
            f.write(f"path: {d}\ntrain: {os.path.join(d, 'train.txt')}\nval: {os.path.join(d, 'heldout.txt')}\nnames:\n")
            f.write("".join(f"  {i}: '{n}'\n" for i, n in names.items()))
        json.dump({"splits": sp, "train": len(tr), "heldout": len(ho)}, open(os.path.join(d, "meta.json"), "w"), indent=1)
    status(stage="data ready")


def train(k):
    from ultralytics import YOLO
    name = f"yolov8n_sp{k}"; runs = os.path.join(OUT, "runs"); run = os.path.join(runs, name)
    yaml = os.path.join(OUT, "data", f"sp{k}", "allsl.yaml")
    last = os.path.join(run, "weights", "last.pt")
    done_flag = os.path.join(run, "train_done.json")
    if os.path.exists(done_flag):
        return run
    status(stage=f"training sp{k}")
    if os.path.exists(last):
        YOLO(last).train(resume=True)
    else:
        m = YOLO(W8N)
        m.train(data=yaml, epochs=150, imgsz=1280, batch=8, workers=4, seed=0, optimizer="SGD", lr0=0.01, momentum=0.937,
                fliplr=0.0, save_period=10, project=runs, name=name, exist_ok=True, pretrained=True, plots=False,
                amp=True, deterministic=False)
    m = YOLO(last)
    json.dump({"model": "yolov8n", "seed": 0, "init": {"init": W8N, "transferred": "all except the 80-class head"},
               "args": {"data": yaml, "epochs": 150, "batch": 8, "imgsz": 1280}, "splits": f"splits/allsl_seed{k}",
               "trained_params": sum(p.numel() for p in m.model.parameters())},
              open(os.path.join(run, "train_meta.json"), "w"), indent=1)
    json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(done_flag, "w"))
    return run


def evaluate(k, run):
    import eval_yolo as EY, eval_single as E
    p = os.path.join(run, "test_metrics.json")
    if os.path.exists(p):
        return
    status(stage=f"evaluating sp{k}")
    res = EY.evaluate_yolo_run(run, E.Data(f"splits/allsl_seed{k}", data=DATA), do_timing=True, log=lambda s: print(s, flush=True))
    json.dump(res, open(p, "w"), indent=1)
    status(**{f"sp{k}": {"mAP": res["mAP"], "box_recall": res.get("box_recall"), "class_error": res.get("class_error_signal"),
                         "epoch": res["epoch"], "ms": res.get("ms_per_image")}})


if __name__ == "__main__":
    try:
        status(stage="start", pid=os.getpid())
        build_data()
        for k in range(5):
            evaluate(k, train(k))
        status(stage="all done")
    except Exception:
        traceback.print_exc(); status(stage="failed", error=traceback.format_exc()[-1500:]); raise
