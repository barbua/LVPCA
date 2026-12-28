#!/usr/bin/env python
"""Test evaluation of the YOLO baselines (YOLOv8s, DC-YOLOv8) with the protocol of eval_r101.py / eval_single.py.

A YOLO checkpoint (Ultralytics, EMA weights) is wrapped in the detect() interface of the other detectors, so that
pyramid_det.evaluate computes every metric with the same code: images are the 960x1280 letterboxed RGB images
(no resize: 960 and 1280 are multiples of the stride 32), scores below 0.01 are dropped, class-wise NMS at IoU 0.5,
at most 100 detections, VOC all-point AP at IoU 0.5 with detections on ignore regions dropped.

  1. checkpoint selection: held-out mAP@0.5 of every saved checkpoint (epochs 11, 21, ..., 141 and the last), the
     same rule as for the other models (Ultralytics' own 'best.pt' fitness is not used);
  2. image threshold tau chosen on the held-out set (image error);
  3. one deterministic test pass: mAP, frequent / rare mAP, per-class AP, box recall, image / presence / class
     error, size bands (mAP and recall at tau), confusions;
  4. timing (unless --no_timing): batch 1, median over 55 test images after 5 warm-up, network + NMS, fp32 and fp16.

The split is the one the YOLO data was built from (data/yolo_allsl/meta.json, default splits/allsl_seed0).
Usage: python eval_yolo.py RUN_DIR [RUN_DIR ...] [--no_timing | --timing_only] [--data data/mtsd_allsl_1280]
       (RUN_DIR = runs/yolov8s0, runs/dc_yolov8s0, ...)
Writes RUN_DIR/test_metrics.json.
"""
import sys, os, json, glob, time, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("YOLO_OFFLINE", "1")
import numpy as np, torch
import eval_single as E
from pyramid_det import evaluate, best_tau, box_iou

dev = "cuda"


class YoloDet:
    """Ultralytics detection checkpoint behind the detect() interface of PyramidDet / SingleDet / R101FPN."""

    def __init__(self, path, half=False):
        from ultralytics.nn.tasks import load_checkpoint
        net, ck = load_checkpoint(path)
        self.net = (net.half() if half else net.float()).to(dev).eval(); self.half = half
        ep = int(ck.get("epoch", -1))     # 0-based; Ultralytics sets -1 in the stripped final checkpoint
        self.epoch = ep + 1 if ep >= 0 else int(ck.get("train_args", {}).get("epochs", 0)) or None
        self.nc = self.net.model[-1].nc

    def eval(self):
        return self

    def train(self, mode=True):          # pyramid_det.evaluate toggles train mode; the YOLO net stays in eval mode
        return self

    def parameters(self):
        return self.net.parameters()

    @torch.no_grad()
    def detect(self, x, N=None, exhaustive=False, T=1.0, score_min=0.01, nms_iou=0.5, max_det=100):
        from ultralytics.utils.nms import non_max_suppression
        p = self.net(x.half() if self.half else x)
        p = p[0] if isinstance(p, (list, tuple)) else p
        out = []
        for o in non_max_suppression(p.float(), conf_thres=score_min, iou_thres=nms_iou, max_det=max_det, agnostic=False):
            b = o[:, [1, 0, 3, 2]]          # anchors as in r101fpn.py: the boxes (only used for evaluate's anchor recall)
            out.append({"boxes": b, "scores": o[:, 4], "classes": o[:, 5].long() + 1,
                        "anchors": b if len(b) else torch.zeros(1, 4, device=o.device)})
        return out


def checkpoints(run):
    ck = sorted(glob.glob(os.path.join(run, "weights", "epoch*.pt")), key=lambda p: int(os.path.basename(p)[5:-3]))
    ck = [p for p in ck if int(os.path.basename(p)[5:-3]) > 0]            # epoch0.pt = after one epoch only
    return ck + [os.path.join(run, "weights", "last.pt")]


@torch.no_grad()
def timing(D, path, half, n=60):
    m = YoloDet(path, half=half); ts = []
    for it, x in enumerate(D.tx[:n]):
        xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        torch.cuda.synchronize(); t0 = time.time(); m.detect(xt); torch.cuda.synchronize()
        if it >= 5:
            ts.append(time.time() - t0)
    return 1000 * float(np.median(ts))


def evaluate_yolo_run(run, D, do_timing=True, log=print):
    K = D.K; sel = []
    for p in checkpoints(run):
        m = YoloDet(p)
        eh = evaluate(m, D.hx, D.hg, D.hi, D.hl, dev, n_cls=K - 1)
        ep = m.epoch
        sel.append({"checkpoint": p, "epoch": ep, "heldout_mAP": eh["mAP"]})
        log(f"  {run}: epoch {ep} held-out mAP {eh['mAP']:.4f}")
        del m; torch.cuda.empty_cache()
    best = max(sel, key=lambda s: s["heldout_mAP"])
    m = YoloDet(best["checkpoint"])
    eh = evaluate(m, D.hx, D.hg, D.hi, D.hl, dev, n_cls=K - 1)
    herr, tau = best_tau(eh["top"], D.hl)
    e = evaluate(m, D.tx, D.tg, D.ti, D.tl, dev, tau=tau, n_cls=K - 1)
    s = E.summarize(D, [e], tau)
    meta = json.load(open(os.path.join(run, "train_meta.json"))) if os.path.exists(os.path.join(run, "train_meta.json")) else {}
    res = {"run": run, "model": meta.get("model", os.path.basename(run).rstrip("0123456789")), "seed": meta.get("seed"),
           "splits": D.splits, "selection": sel, "checkpoint": best["checkpoint"], "epoch": best["epoch"],
           "params": sum(p.numel() for p in m.parameters()), "tau": tau, "heldout_mAP": eh["mAP"], "heldout_image_error": herr,
           "mAP": s["mAP_mean"], **{k: v for k, v in s.items() if k not in ("mAP_mean", "mAP_std", "mAP_draws", "windows_per_image")},
           "init": meta.get("init")}
    conf = collections.Counter(); matched = 0                        # confusions as in eval_r101.py
    for d, g in zip(e["dets"], D.tg):
        for b in g:
            if not len(d["boxes"]):
                continue
            iou = box_iou(b[None, :4], d["boxes"])[0]; ok = iou >= 0.5
            if ok.any():
                j = int(torch.where(ok, d["scores"], torch.full_like(d["scores"], -1)).argmax()); matched += 1
                if int(d["classes"][j]) != int(b[4]):
                    conf[(D.classes[int(b[4])], D.classes[int(d["classes"][j])])] += 1
    res.update({"confusions_top": [[t, p, n] for (t, p), n in conf.most_common(12)], "gt_matched": matched, "n_confusions": sum(conf.values())})
    del m; torch.cuda.empty_cache()
    if do_timing:
        res["ms_per_image"] = timing(D, best["checkpoint"], half=False); res["ms_per_image_fp16"] = timing(D, best["checkpoint"], half=True)
    log(f"{run}: epoch {res['epoch']} | test mAP {res['mAP']:.4f} freq {res['mAP_frequent']:.3f} rare {res['mAP_rare']:.3f} "
        f"box rec {res['box_recall']:.3f} img err {res['image_error']:.3f} cls err {res['class_error_signal']:.3f} | bands "
        + " ".join(f"{k}:{v['mAP']:.3f}/{v['recall_at_tau']:.3f}" for k, v in res["bands"].items())
        + (f" | {res['ms_per_image']:.1f} ms fp32, {res['ms_per_image_fp16']:.1f} ms fp16" if do_timing else ""))
    return res


def main():
    argv = sys.argv[1:]
    runs = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--data")]
    if not runs:
        raise SystemExit(__doc__)
    data = argv[argv.index("--data") + 1] if "--data" in argv else E.DATA

    def split_of(run):
        """The split a run was trained on: the meta.json of the dataset copy recorded in its train_meta.json
        (yolo_data.py writes the split directory there). Runs trained on different splits must be scored on
        their own held-out set, or the checkpoint and tau are chosen on images the model trained on."""
        for p in (os.path.join(run, "train_meta.json"),):
            if os.path.exists(p):
                y = json.load(open(p)).get("args", {}).get("data")
                m = os.path.join(os.path.dirname(y), "meta.json") if y else None
                if m and os.path.exists(m):
                    return json.load(open(m))["splits"]
        m = "data/yolo_allsl/meta.json"                      # layout of the original single-split runs
        return json.load(open(m))["splits"] if os.path.exists(m) else None

    cache = {}

    def data_for(run):
        sp = split_of(run)
        if sp not in cache:
            cache[sp] = E.Data(sp, data=data)
            print(f"  split {sp}", flush=True)
        return cache[sp]
    if "--timing_only" in argv:          # add timing to existing results (run on an idle GPU)
        for run in runs:
            D = data_for(run)
            p = os.path.join(run, "test_metrics.json"); res = json.load(open(p))
            res["ms_per_image"] = timing(D, res["checkpoint"], half=False); res["ms_per_image_fp16"] = timing(D, res["checkpoint"], half=True)
            json.dump(res, open(p, "w"), indent=1)
            print(f"{run}: {res['ms_per_image']:.1f} ms fp32, {res['ms_per_image_fp16']:.1f} ms fp16 per image", flush=True)
        return
    for run in runs:
        res = evaluate_yolo_run(run, data_for(run), do_timing="--no_timing" not in argv)
        res["protocol"] = __doc__.split("\n\n")[1]
        json.dump(res, open(os.path.join(run, "test_metrics.json"), "w"), indent=1); print("wrote", os.path.join(run, "test_metrics.json"), flush=True)


if __name__ == "__main__":
    main()
