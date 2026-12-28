#!/usr/bin/env python
"""Train the YOLOv8s baselines on the 30-class task with Ultralytics' own training recipe.

Protocol (chosen with the user: COCO-pretrained, the detector's own recipe):
  - weights: the official COCO-pretrained yolov8s.pt. For DC-YOLOv8 (dc_yolov8s.yaml) every COCO tensor of a layer
    that DC-YOLOv8 leaves unchanged (same type and shape) is transferred; the new MDC / DC / fusion layers start
    from Ultralytics' default initialization.
  - Ultralytics defaults, except: imgsz 1280 (the 960x1280 images are used at native resolution), 150 epochs,
    batch 8, fliplr 0 (a mirrored speed-limit sign changes its digits), optimizer SGD with lr0 0.01 and
    momentum 0.937 (the YOLOv8 paper recipe; 'auto' would pick AdamW from the iteration count), and
    save_period 10, so the checkpoint is chosen on the held-out set with the shared protocol (eval_yolo.py), as
    for every other model.
  - data: data/yolo_allsl/allsl.yaml from yolo_data.py (train = train list, val = held-out list).

Usage: python train_yolo.py --model yolov8s [--seed 0] [--epochs 150] [--out runs]
                            [--dinov3_repo DIR] [--dinov3_weights FILE]   (dinov3_yolov8s: layer 0 is frozen)
                            [--data data/yolo_allsl/allsl.yaml] [--weights weights/yolo/yolov8s.pt]
                            [--loader threads|processes] [--freeze 10]
Writes <out>/<model><seed>/ (Ultralytics run dir: weights/epochN.pt, last.pt, results.csv, args.yaml).
"""
import argparse, os, sys, json
os.environ.setdefault("YOLO_OFFLINE", "1")          # never download anything; weights come from --weights


def use_thread_loader():
    """Replace Ultralytics' multi-process DataLoader with threads. The sandbox this runs in forbids both ways
    PyTorch passes tensors from worker processes (Unix sockets for file-descriptor sharing; torch_shm_manager for
    file-system sharing). Threads suffice because the image decoding and augmentation (OpenCV) release the GIL.
    The loader keeps InfiniteDataLoader's interface (sampler, batch_size, dataset, reset, close); only the iteration
    is replaced: batches from the same shuffled batch sampler, each image loaded on a thread pool with a lookahead of
    `prefetch` batches. Image order and augmentation are those of Ultralytics' loader; randomness is not bitwise
    reproducible across runs (as with deterministic=False)."""
    import math, collections
    from concurrent.futures import ThreadPoolExecutor
    import torch
    import ultralytics.data.build as B
    import ultralytics.models.yolo.detect.train as DT
    import ultralytics.models.yolo.detect.val as DV

    class ThreadInfiniteLoader(B.InfiniteDataLoader):
        threads, prefetch = 8, 4

        def __iter__(self):
            ds, fn = self.dataset, self.collate_fn
            batches = iter(self.batch_sampler.sampler)            # one epoch of index lists
            with ThreadPoolExecutor(self.threads) as ex:
                q = collections.deque()
                for _ in range(self.prefetch):
                    b = next(batches, None)
                    if b is None:
                        break
                    q.append([ex.submit(ds.__getitem__, i) for i in b])
                while q:
                    fut = q.popleft()
                    b = next(batches, None)
                    if b is not None:
                        q.append([ex.submit(ds.__getitem__, i) for i in b])
                    yield fn([x.result() for x in fut])

        def close(self):
            pass

        def reset(self):
            pass

    def build_dataloader(dataset, batch, workers, shuffle=True, rank=-1, drop_last=False, pin_memory=True, device="cuda"):
        n = len(dataset); batch = min(batch, n)
        drop_last = drop_last and n > batch > 0 and n % batch != 0
        g = torch.Generator(); g.manual_seed((6148914691236517205 + torch.initial_seed()) % (1 << 64))
        dl = ThreadInfiniteLoader(dataset=dataset, batch_size=batch, shuffle=shuffle, num_workers=0, pin_memory=False,
                                  collate_fn=getattr(dataset, "collate_fn", None), generator=g, drop_last=drop_last)
        dl.threads = max(1, workers)
        return dl

    B.build_dataloader = DT.build_dataloader = DV.build_dataloader = build_dataloader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def build(model, weights, out_dir):
    """YOLOv8s: the COCO checkpoint itself. DC-YOLOv8s and DINOv3-YOLOv8s: an Ultralytics checkpoint initialized
    from it (dc_yolov8 / dinov3_yolo.make_init_ckpt). Loading from a checkpoint matters: Ultralytics' trainer
    rebuilds a model built from a yaml from scratch, while a checkpoint-loaded model's weights are passed on
    (pretrained=True)."""
    from ultralytics import YOLO
    if model == "yolov8s":
        return YOLO(weights), {"init": weights, "transferred": "all except the 80-class head"}
    os.makedirs(out_dir, exist_ok=True)
    if model == "dinov3_yolov8s":
        import dinov3_yolo                              # registers DINOv3Trunk with Ultralytics
        init = os.path.join(out_dir, "dinov3_yolov8s_coco_init.pt")
        n, nd, ns = dinov3_yolo.make_init_ckpt(weights, init)
    else:
        import dc_yolov8                                # registers MDC / DCBlock / DCStack with Ultralytics
        init = os.path.join(out_dir, "dc_yolov8s_coco_init.pt")
        n, nd, ns = dc_yolov8.make_init_ckpt(weights, init)
    return YOLO(init), {"init": init, "transferred_tensors": n, "model_tensors": nd, "coco_tensors": ns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["yolov8s"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data", default="data/yolo_allsl/allsl.yaml")
    ap.add_argument("--weights", default="weights/yolo/yolov8s.pt", help="COCO-pretrained yolov8s.pt")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set (smoke tests)")
    ap.add_argument("--name", default=None, help="run directory name (default <model><seed>); use it when the "
                                                 "runs of a model vary the data split rather than the seed")
    ap.add_argument("--freeze", type=int, default=0,
                    help="freeze the first N layers (10 = the whole YOLOv8s backbone through SPPF; run name gets _frozen)")
    ap.add_argument("--loader", choices=["threads", "processes"], default="threads",
                    help="threads: thread-pool loader (needed in sandboxes without worker IPC; used for seed 0); "
                         "processes: Ultralytics' own multi-process DataLoader (same augmentation pipeline)")
    import train_mtsd; train_mtsd.add_dinov3_args(ap)   # --dinov3_repo / --dinov3_weights (dinov3_yolov8s only)
    a = ap.parse_args()
    train_mtsd.set_dinov3(a.dinov3_repo, a.dinov3_weights)
    if a.model == "dinov3_yolov8s" and not a.freeze:
        a.freeze = 1                       # layer 0 is the DINOv3 trunk: frozen by design, not an ablation
    if a.loader == "threads":
        use_thread_loader()
    # _frozen marks the frozen-backbone ablation of YOLOv8s; the DINOv3 trunk is frozen by construction
    name = a.name or f"{a.model}{'_frozen' if a.freeze and a.model != 'dinov3_yolov8s' else ''}{a.seed}"
    m, init = build(a.model, a.weights, os.path.join(a.out, name))
    print("init:", json.dumps(init), flush=True)
    m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, seed=a.seed,
            optimizer="SGD", lr0=0.01, momentum=0.937, fliplr=0.0, save_period=10, fraction=a.fraction,
            project=os.path.abspath(a.out), name=name, exist_ok=True, pretrained=True, plots=False,
            amp=True, deterministic=False, freeze=a.freeze or None)
    ymeta = os.path.join(os.path.dirname(os.path.abspath(a.data)), "meta.json")   # which split this copy is
    json.dump({"model": a.model + ("_frozen" if a.freeze else ""), "seed": a.seed, "init": init, "args": vars(a),
               "splits": json.load(open(ymeta))["splits"] if os.path.exists(ymeta) else None,
               "trained_params": sum(p.numel() for n, p in m.model.named_parameters()
                                     if not any(n.startswith(f"model.{i}.") for i in range(a.freeze)))},
              open(os.path.join(a.out, name, "train_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
