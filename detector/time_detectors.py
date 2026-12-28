"""Per-frame detection time of the template detectors and of the full-image YOLOv8s (MTSD validation split, 646 frames).

Usage: python time_detectors.py ARM SPLITS [--n N]
  ARM = yolo   : YOLOv8s templates (tmpl30_yolo/k{k}/templates_jit.pt) + COCO-trunk reader (greedy_readerycf2.pt)
        dino   : DINOv3 templates (tmpl30_jit/k{k}/templates_jit.pt) + DINOv3 reader (greedy_reader2.pt)
        full   : full-image YOLOv8s (detection_data/runs/yolov8s0 | yolov8s_sp{k}, test checkpoint), network + NMS
Protocol (as eval_yolo.py timing): batch 1, fp32 as in the evaluated code, 5 warm-up frames, then every test frame;
the 960x1280 letterboxed frame is on the GPU and the original image decoded in RAM before the clock starts (decoding
and letterboxing are not timed for any detector); torch.cuda.synchronize() at every stage boundary.
Template detector, timed stages per frame:
  prop   : proposal trunk at three scales + position head + scale MLP, pi over all 96,000 windows, top 300 sorted
  refine : per refinement, the 160-px context crop from the original image (PIL, CPU), crop features, 3 families x 20
           iterations, lowest-energy family, suppression of the remaining candidates
  read   : per refinement, the 64x64 aligned RGB patch (PIL, CPU) + reader + log-softmax + score fusion
  final  : class-wise NMS of the fused detections
The greedy loop stops at the partition's held-out threshold tau_s (selected as in the paper, 'full' fusion arm), so the
refinement counts reproduce Table 3; they are checked against the stored greedy_test_all.npz.
Writes timing/{ARM}_sp{k}.csv (per frame) and prints a summary.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, time
import numpy as np, torch
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
a = sys.argv; ARM = a[1]; SPLITS = [int(s) for s in a[2].split(",")]
NMAX = int(a[a.index("--n") + 1]) if "--n" in a else None
os.environ["TMPL30_FEAT"] = "yolo" if ARM == "yolo" else "dinov3"
if ARM == "dino":
    os.environ["TMPL30_TAG"] = "_jit"
import tmpl30_common as C
MC = C.MC; DATA = os.path.join(C.DATA, "mtsd_allsl_1280")
sys.path.insert(0, MC); os.environ.setdefault("YOLO_OFFLINE", "1")
CPU = "--cpu" in a; THREADS = int(a[a.index("--threads") + 1]) if "--threads" in a else None
if THREADS:
    torch.set_num_threads(THREADS)
dev = "cpu" if CPU else "cuda"; OUT = os.path.join(HERE, "timing"); os.makedirs(OUT, exist_ok=True)
DEVTAG = (f"cpu{torch.get_num_threads()}" if CPU else "gpu")
torch.backends.cudnn.benchmark = False


def sync():
    if not CPU:
        torch.cuda.synchronize()


def in_mc(fn):
    cwd = os.getcwd(); os.chdir(MC)
    try:
        return fn()
    finally:
        os.chdir(cwd)


def test_items(split):
    from pyramid_ats import load_splits
    def f():
        tr, ho, te = load_splits("mtsd_allsl.json", f"splits/allsl_seed{split}", None, data_root=DATA)
        return te
    return in_mc(f)


def frame(item):
    """Letterboxed 960x1280 RGB uint8 frame as used by all detectors (pre-letterboxed files of the MC study)."""
    p = os.path.join(DATA, "val", item["key"] + ".jpg")
    if not os.path.exists(p):
        p = item.get("path", p)
    return np.asarray(Image.open(p).convert("RGB"))


# ---------------------------------------------------------------- full-image YOLOv8s
def run_full(split):
    import torchvision
    _nms = torchvision.ops.nms                               # torchvision here is a CPU build: NMS on the CPU
    torchvision.ops.nms = lambda b, sc, iou: _nms(b.cpu(), sc.cpu(), iou).to(b.device)
    import eval_yolo as EY
    EY.dev = dev
    run = os.path.join(MC, "runs", "yolov8s0" if split == 0 else f"yolov8s_sp{split}")
    ck = json.load(open(os.path.join(run, "test_metrics.json")))["checkpoint"]
    ck = os.path.join(MC, ck) if not os.path.isabs(ck) else ck
    m = in_mc(lambda: EY.YoloDet(ck, half=False))
    te = test_items(split)[:NMAX]; rows = []
    for it, item in enumerate([te[0]] * 5 + te):
        x = frame(item); xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        sync(); t0 = time.perf_counter(); det = m.detect(xt); sync(); t = time.perf_counter() - t0
        if it >= 5:
            rows.append(dict(img=it - 5, total_ms=1000 * t, n_det=len(det[0]["scores"])))
    return rows, dict(checkpoint=ck)


# ---------------------------------------------------------------- template detectors
def held_out_tau(root, tag, split):
    r = json.load(open(os.path.join(HERE, root, "results_greedy", f"sp{split}_all_lp{tag}.json")))["arms"]["full"]
    t = max(r, key=lambda x: r[x]["heldout_mAP"])
    return float(t), r[t]["test"]["refinements_per_image"]


def patch(A, ob, SIZE=64, MARGIN=1.25):                      # = tmpl30_patches.patch
    H, W = A.shape[:2]
    cy, cx = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
    h, w = max(ob[2] - ob[0], 1.0) * MARGIN, max(ob[3] - ob[1], 1.0) * MARGIN
    y0, x0 = cy - h / 2, cx - w / 2
    yi0, xi0 = int(np.floor(y0)) - 2, int(np.floor(x0)) - 2; yi1, xi1 = int(np.ceil(y0 + h)) + 2, int(np.ceil(x0 + w)) + 2
    ys = np.clip(np.arange(yi0, yi1), 0, H - 1); xs = np.clip(np.arange(xi0, xi1), 0, W - 1)
    reg = Image.fromarray(A[ys][:, xs])
    method = Image.LANCZOS if max(h, w) > SIZE else Image.BICUBIC
    return np.asarray(reg.resize((SIZE, SIZE), method, box=(x0 - xi0, y0 - yi0, x0 - xi0 + w, y0 - yi0 + h)))


def anchor_iou(anc, box):
    y0 = np.maximum(anc[:, 0], box[0]); x0 = np.maximum(anc[:, 1], box[1]); y1 = np.minimum(anc[:, 2], box[2]); x1 = np.minimum(anc[:, 3], box[3])
    inter = np.clip(y1 - y0, 0, None) * np.clip(x1 - x0, 0, None)
    ar = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (ar(anc) + ar(box) - inter)


def nms_classwise(boxes, scores, classes, iou=0.5):
    keep = []
    order = np.argsort(-scores)
    for i in order:
        if all(classes[j] != classes[i] or anchor_iou(boxes[j:j + 1], boxes[i])[0] < iou for j in keep):
            keep.append(i)
    return keep


def run_template(split):
    from pyramid_det import PyramidDet, make_anchors, DENSE
    from pyramid_ats import load_ckpt
    from tmpl30_fit import Refiner, load_fits
    from tmpl30_yolo import make_front
    import tmpl30_reader2 as R2
    root, tag = (C.ROOT, "ycf2") if ARM == "yolo" else (C.ROOT, "2")
    KD = os.path.join(HERE, root, f"k{split}")
    tau, ref_paper = held_out_tau(root, tag, split)
    # proposal network (trunk + position head + scale MLP of PROP_RUNS/sp{k})
    run = C.prop_run(split)
    A_ = json.load(open(os.path.join(run, "history.json")))["args"]; sel = json.load(open(os.path.join(run, "selection.json")))
    T = sel["T"] if "T" in sel else json.load(open(os.path.join(run, "test_metrics_eval_single.json")))["T"]
    K = len(json.load(open(os.path.join(MC, "mtsd_allsl.json")))["meta"]["classes"])
    def mk():
        m = PyramidDet(K, trunk=A_["trunk"], sparse_patch=A_["sparse_patch"], trunk_weights=A_.get("trunk_weights")).to(dev)
        load_ckpt(m, os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/"))), dev); return m.eval()
    P = in_mc(mk)
    # templates and front end
    ck = torch.load(os.path.join(KD, "templates_jit.pt"), weights_only=False, map_location=dev)
    MU, W = ck["chan_mean"].to(dev), ck["chan_W"].to(dev)
    fe = make_front(split, dev)
    REF = Refiner(fe, MU, W, load_fits(ck, dev), steps=int(os.environ.get("TMPL30_STEPS", 20)), recrop=0, dev=dev)
    # reader
    if ARM == "yolo":
        reader = in_mc(lambda: R2.Reader3(split, ft=2, up=2, weights="coco")).to(dev)
    else:
        reader = R2.Reader2().to(dev)
    reader.load_state_dict(torch.load(os.path.join(KD, f"greedy_reader{tag}.pt"), weights_only=False, map_location=dev)["state_dict"]); reader.eval()
    # score fusion: multinomial logistic regression of the paper (31 classes; 4 proposal terms; 3 x 8 fit-quality terms);
    # the timing does not depend on the parameter values
    g = torch.Generator(device=dev).manual_seed(0)
    fb_, fbeta = torch.ones((), device=dev), torch.zeros(K, device=dev)
    fw, fgam = torch.randn(4, device=dev, generator=g), torch.randn(3, 8, device=dev, generator=g)
    HW = C.image_sizes(); te = test_items(split)[:NMAX]
    stored = np.load(os.path.join(KD, "greedy_test_all.npz"))
    st_img, st_s = stored["d0_img"], stored["d0_s"]

    @torch.no_grad()
    def detect(x, Aorig, hw):
        t = {}
        sync(); t0 = time.perf_counter()
        xl = P.linear_transform(x); B, _, H, W_ = xl.shape
        maps = P.level_maps(xl, DENSE); fused = P.fused_grid(maps, H, W_)
        o, lq = P.pos_head(fused)[:, 0], P.log_q_grid(fused); _, h, w = o.shape; S = lq.shape[-1]
        anc = make_anchors(H, W_, dev).reshape(S, h, w, 4)
        p = torch.softmax(o.reshape(1, -1) / T, -1).reshape(1, h, w)
        pi = (p[..., None] * lq.exp()).permute(0, 3, 1, 2).reshape(-1)
        top = pi.topk(300)                                   # sorted by pi, descending
        idx = top.indices; kk, rem = idx // (h * w), idx % (h * w); ii, jj = rem // w, rem % w
        ancs = anc[kk, ii, jj].cpu().numpy().astype(np.float64)
        ov = o[0, ii, jj]; lqv = lq[0, ii, jj, kk]
        s_all = (torch.sigmoid(ov) * lqv.exp()).cpu().numpy(); piv = top.values.cpu().numpy()
        sync(); t["prop"] = time.perf_counter() - t0
        alive = np.ones(300, bool); dets = []; t["refine"] = t["read"] = 0.0; n_ref = 0; s_seq = []
        cy_a = (ancs[:, 0] + ancs[:, 2]) / 2; cx_a = (ancs[:, 1] + ancs[:, 3]) / 2
        for rnd in range(15):
            cand = np.nonzero(alive)[0]
            if not len(cand) or s_all[cand[0]] < tau:
                break
            c = cand[0]; s_seq.append(s_all[c])
            sync(); t1 = time.perf_counter()
            out = REF([Aorig], C.lb_to_orig(ancs[c], hw)[None])
            fam = int(out["fam"][0]); box_o = out["box"][0, fam]; box = C.orig_to_lb(box_o, hw)
            alive[c] = False
            inside = (cy_a >= box[0]) & (cy_a <= box[2]) & (cx_a >= box[1]) & (cx_a <= box[3])
            alive &= ~((anchor_iou(ancs, box) >= 0.3) | inside)
            sync(); t2 = time.perf_counter(); t["refine"] += t2 - t1
            xr = torch.from_numpy(patch(Aorig, box_o)).to(dev).permute(2, 0, 1)[None].float() / 255
            lp = torch.log_softmax(reader(xr), 1)[0]
            E0 = torch.as_tensor(out["E0"][0], device=dev).clamp_min(1e-6); ET = torch.as_tensor(out["ET"][0], device=dev).clamp_min(1e-6)
            phi = torch.cat([ET.log()[:, None], (ET / E0).log()[:, None], torch.as_tensor(np.abs(out["drift"][0]), device=dev, dtype=torch.float32).reshape(3, -1),
                             (1 - torch.as_tensor(out["iou_move"][0], device=dev))[:, None], (torch.arange(3, device=dev) == fam).float()[:, None]], 1).float()
            prop = torch.stack([ov[c], lqv[c], torch.log(torch.as_tensor(max(piv[c], 1e-12), device=dev)), torch.zeros((), device=dev)])
            z = fb_ * lp + fbeta; z[1:] = z[1:] + (fw * prop).sum() + (fgam * phi[:, :8]).sum(1)[torch.as_tensor(C.FAMILY[1:], device=dev)]
            q = torch.softmax(z, 0); cls = int(q[1:].argmax()) + 1; sc = float(q[cls])
            sync(); t3 = time.perf_counter(); t["read"] += t3 - t2
            dets.append((box, sc, cls)); n_ref += 1
        sync(); t4 = time.perf_counter()
        if dets:
            nms_classwise(np.stack([d[0] for d in dets]), np.array([d[1] for d in dets]), np.array([d[2] for d in dets]))
        t["final"] = time.perf_counter() - t4
        t["total"] = time.perf_counter() - t0
        return t, n_ref, s_seq

    rows = []
    for it, item in enumerate([te[0]] * 5 + te):
        x = frame(item); xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        Aorig = np.asarray(C.load_image(item["key"])); hw = HW[item["key"]]
        t, n_ref, s_seq = detect(xt, Aorig, hw)
        if it >= 5:
            i = it - 5
            ss = st_s[st_img == i]; n_st = int(np.argmax(ss < tau)) if (ss < tau).any() else len(ss)
            rows.append(dict(img=i, n_ref=n_ref, n_ref_stored=n_st, **{k + "_ms": 1000 * v for k, v in t.items()}))
    return rows, dict(tau=tau, refinements_paper=ref_paper)


def run_template_fast(split):
    """Optimized inference of the same detector: fused three-family fitter, CUDA graphs on the GPU (proposal network +
    top-300 ranking; crop features + 3 x 20 iterations; reader), fusion and suppression in NumPy."""
    from pyramid_det import PyramidDet, make_anchors, DENSE
    from pyramid_ats import load_ckpt
    from tmpl30_fit import load_fits
    from tmpl30_yolo import make_front
    from tmpl30_fast import FusedFamilies, GraphRunner, context_crop as fast_crop, patch as fast_patch
    import tmpl30_reader2 as R2
    root, tag = (C.ROOT, "ycf2") if ARM == "yolo" else (C.ROOT, "2")
    KD = os.path.join(HERE, root, f"k{split}")
    tau, ref_paper = held_out_tau(root, tag, split)
    run = C.prop_run(split)
    A_ = json.load(open(os.path.join(run, "history.json")))["args"]; sel = json.load(open(os.path.join(run, "selection.json")))
    T = sel["T"] if "T" in sel else json.load(open(os.path.join(run, "test_metrics_eval_single.json")))["T"]
    K = len(json.load(open(os.path.join(MC, "mtsd_allsl.json")))["meta"]["classes"])
    def mk():
        m = PyramidDet(K, trunk=A_["trunk"], sparse_patch=A_["sparse_patch"], trunk_weights=A_.get("trunk_weights")).to(dev)
        load_ckpt(m, os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/"))), dev); return m.eval()
    P = in_mc(mk)
    ck = torch.load(os.path.join(KD, "templates_jit.pt"), weights_only=False, map_location=dev)
    MU, W = ck["chan_mean"].to(dev), ck["chan_W"].to(dev)
    fe = make_front(split, dev).eval()
    FF = FusedFamilies(load_fits(ck, dev), steps=int(os.environ.get("TMPL30_STEPS", 20))).to(dev).eval()
    if ARM == "yolo":
        reader = in_mc(lambda: R2.Reader3(split, ft=2, up=2, weights="coco")).to(dev)
    else:
        reader = R2.Reader2().to(dev)
    reader.load_state_dict(torch.load(os.path.join(KD, f"greedy_reader{tag}.pt"), weights_only=False, map_location=dev)["state_dict"]); reader.eval()
    H0, W0 = 960, 1280
    rng = np.random.default_rng(0)
    fbeta, fw, fgam = np.zeros(K, np.float32), rng.standard_normal(4).astype(np.float32), rng.standard_normal((3, 8)).astype(np.float32)
    FAMC = C.FAMILY[1:]

    with torch.no_grad():                                   # anchor grid of the 960x1280 frame (fixed)
        xl = P.linear_transform(torch.zeros(1, 3, H0, W0, device=dev)); _, _, Hx, Wx = xl.shape
        fused = P.fused_grid(P.level_maps(xl, DENSE), Hx, Wx); _, hx, wx = P.pos_head(fused)[:, 0].shape; Sx = P.log_q_grid(fused).shape[-1]
        ANC = make_anchors(Hx, Wx, dev).reshape(Sx, hx, wx, 4).contiguous(); del xl, fused

    @torch.no_grad()
    def prop_fn(x):
        xl = P.linear_transform(x); B, _, H, W_ = xl.shape
        maps = P.level_maps(xl, DENSE); fused = P.fused_grid(maps, H, W_)
        o, lq = P.pos_head(fused)[:, 0], P.log_q_grid(fused); _, h, w = o.shape; S = lq.shape[-1]
        anc = ANC
        p = torch.softmax(o.reshape(1, -1) / T, -1).reshape(1, h, w)
        pi = (p[..., None] * lq.exp()).permute(0, 3, 1, 2).reshape(-1)
        top = pi.topk(300)
        idx = top.indices; kk, rem = idx // (h * w), idx % (h * w); ii, jj = rem // w, rem % w
        ov = o[0, ii, jj]; lqv = lq[0, ii, jj, kk]
        return torch.cat([anc[kk, ii, jj], (torch.sigmoid(ov) * lqv.exp())[:, None], top.values[:, None], ov[:, None], lqv[:, None]], 1)

    @torch.no_grad()
    def fit_fn(crop, p0):
        I = crop.permute(0, 3, 1, 2).float() / 255
        Fm = torch.einsum("bchw,kc->bkhw", fe(I).float() - MU[None, :, None, None], W)
        p, d, E0, ET = FF.run(Fm, p0)
        return torch.cat([p, d, E0[:, None], ET[:, None]], 1)

    @torch.no_grad()
    def read_fn(patch_u8):
        return torch.log_softmax(reader(patch_u8.permute(0, 3, 1, 2).float() / 255), 1)

    ex_x = torch.zeros(1, 3, H0, W0, device=dev); ex_c = torch.zeros(1, 160, 160, 3, dtype=torch.uint8, device=dev)
    ex_p = torch.tensor([[80.0, 80.0, float(np.log(49.5)), float(np.log(49.5))]], dtype=torch.float32, device=dev); ex_r = torch.zeros(1, 64, 64, 3, dtype=torch.uint8, device=dev)
    if CPU:
        PROP, FIT, READ = prop_fn, fit_fn, read_fn
    else:
        PROP, FIT, READ = GraphRunner(prop_fn, ex_x), GraphRunner(fit_fn, ex_c, ex_p), GraphRunner(read_fn, ex_r)
    pin = lambda t: t
    HW = C.image_sizes(); te = test_items(split)[:NMAX]
    stored = np.load(os.path.join(KD, "greedy_test_all.npz"))
    st_img, st_s, st_box, st_fam = stored["d0_img"], stored["d0_s"], stored["d0_fit_box"], stored["d0_fam"]

    def detect(x, Aorig, hw):
        t = {}
        sync(); t0 = time.perf_counter()
        R = PROP(x).cpu().numpy().astype(np.float64)
        ancs, s_all, piv, ov, lqv = R[:, :4], R[:, 4], R[:, 5], R[:, 6], R[:, 7]
        t["prop"] = time.perf_counter() - t0
        alive = np.ones(300, bool); dets = []; t["refine"] = t["read"] = t["crop"] = t["fit"] = t["patch"] = t["reader"] = 0.0; boxes = []
        cy_a = (ancs[:, 0] + ancs[:, 2]) / 2; cx_a = (ancs[:, 1] + ancs[:, 3]) / 2
        for rnd in range(15):
            cand = np.nonzero(alive)[0]
            if not len(cand) or s_all[cand[0]] < tau:
                break
            c = cand[0]
            t1 = time.perf_counter()
            crop, b, f, org = fast_crop(Aorig, C.lb_to_orig(ancs[c], hw))
            ta = time.perf_counter(); t["crop"] = t.get("crop", 0.0) + ta - t1
            p0 = np.array([[b[0], b[1], np.log(b[2]), np.log(b[3])]], np.float32)
            out = FIT(pin(torch.from_numpy(crop[None])).to(dev, non_blocking=True), torch.from_numpy(p0).to(dev)).cpu().numpy()
            t["fit"] = t.get("fit", 0.0) + time.perf_counter() - ta
            p, d, E0, ET = out[:, :4], out[:, 4:8], out[:, 8], out[:, 9]
            fam = int(np.argmin(ET)); box_o = C.crop_pose_to_orig(p[fam], f, org); box = C.orig_to_lb(box_o, hw)
            alive[c] = False
            inside = (cy_a >= box[0]) & (cy_a <= box[2]) & (cx_a >= box[1]) & (cx_a <= box[3])
            alive &= ~((anchor_iou(ancs, box) >= 0.3) | inside)
            t2 = time.perf_counter(); t["refine"] += t2 - t1
            pa = fast_patch(Aorig, box_o); tb = time.perf_counter(); t["patch"] = t.get("patch", 0.0) + tb - t2
            lp = READ(pin(torch.from_numpy(pa[None])).to(dev, non_blocking=True)).cpu().numpy()[0]
            t["reader"] = t.get("reader", 0.0) + time.perf_counter() - tb
            drift = np.abs(p - p0); ET_, E0_ = np.maximum(ET, 1e-6), np.maximum(E0, 1e-6)
            phi = np.concatenate([np.log(ET_)[:, None], np.log(ET_ / E0_)[:, None], drift, np.zeros((3, 1)), (np.arange(3) == fam)[:, None]], 1)
            zz = lp + fbeta; zz[1:] += fw @ np.array([ov[c], lqv[c], np.log(max(piv[c], 1e-12)), 0.0]) + (fgam * phi).sum(1)[FAMC]
            q = np.exp(zz - zz.max()); q /= q.sum(); cls = int(q[1:].argmax()) + 1
            t3 = time.perf_counter(); t["read"] += t3 - t2
            dets.append((box, float(q[cls]), cls)); boxes.append(box)
        t4 = time.perf_counter()
        if dets:
            nms_classwise(np.stack([d_[0] for d_ in dets]), np.array([d_[1] for d_ in dets]), np.array([d_[2] for d_ in dets]))
        t["final"] = time.perf_counter() - t4
        t["total"] = time.perf_counter() - t0
        return t, boxes

    rows = []
    for it, item in enumerate([te[0]] * 5 + te):
        x = frame(item); xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(dev).float() / 255.
        Aorig = np.asarray(C.load_image(item["key"])); hw = HW[item["key"]]
        t, boxes = detect(xt, Aorig, hw)
        if it >= 5:
            i = it - 5
            sel_ = np.nonzero(st_img == i)[0]; ss = st_s[sel_]
            n_st = int(np.argmax(ss < tau)) if (ss < tau).any() else len(ss)
            ref_boxes = st_box[sel_[:n_st], st_fam[sel_[:n_st]]]
            n = min(len(boxes), n_st)
            bd = float(np.max(np.abs(np.stack(boxes[:n]) - ref_boxes[:n]))) if n else 0.0
            rows.append(dict(img=i, n_ref=len(boxes), n_ref_stored=n_st, box_maxdiff_px=bd, **{k + "_ms": 1000 * v for k, v in t.items()}))
    return rows, dict(tau=tau, refinements_paper=ref_paper, fast=True)


FAST = "--fast" in a
if FAST:
    DEVTAG += "_fast"

for k in SPLITS:
    t0 = time.time()
    rows, meta = run_full(k) if ARM == "full" else (run_template_fast(k) if FAST else run_template(k))
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f"{ARM}_{DEVTAG}_sp{k}.csv"), index=False)
    msg = f"{ARM} {DEVTAG} sp{k}: {len(df)} frames, total mean {df.total_ms.mean():.2f} ms, median {df.total_ms.median():.2f} ms"
    if ARM != "full":
        msg += (f" | prop {df.prop_ms.mean():.2f} refine {df.refine_ms.mean():.2f} read {df.read_ms.mean():.2f} final {df.final_ms.mean():.3f}"
                f" | refinements {df.n_ref.mean():.3f} (stored {df.n_ref_stored.mean():.3f}, paper {meta['refinements_paper']:.3f}, tau {meta['tau']})"
                f" | per-refinement {(df.refine_ms.sum() + df.read_ms.sum()) / max(df.n_ref.sum(), 1):.2f} ms"
                f" | count match {(df.n_ref == df.n_ref_stored).mean():.3f}"
                + (f" | box maxdiff median {df.box_maxdiff_px.median():.3f} p95 {df.box_maxdiff_px.quantile(0.95):.3f} px" if "box_maxdiff_px" in df else ""))
    print(msg, f"| {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(meta, n=len(df)), open(os.path.join(OUT, f"{ARM}_{DEVTAG}_sp{k}_meta.json"), "w"))
