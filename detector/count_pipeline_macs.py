"""Multiply-accumulates (MACs) of every stage of the on-sensor detection pipeline, counted from layer shapes with
forward hooks on the implemented modules (one MAC per weight application of Conv2d / Linear), CPU, partition 0.

Usage: TMPL30_FEAT=yolo TMPL30_VER=_c PROP_RUNS=props_runs_coco python count_pipeline_macs.py
Stages: the proposal distribution on a 960x1280 frame (dense trunk levels f = 1, 0.71, 0.5 + position and
scale heads), the detector's window head (dense head maps; sparse-level patch per sampled window), one iteration of
each family template (regressor by hooks + PCA projection 2*D*k + bilinear sampling 4*D), the trunk on the 2x
template crop + channel projection, the COCO-YOLOv8s reader on the 2x 64-px aligned patch, and the full-image
YOLOv8s detector on the same frame. Writes pipeline_macs.json.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ["TMPL30_FEAT"] = "yolo"; os.environ.setdefault("YOLO_OFFLINE", "1")
import tmpl30_common as C

torch.set_grad_enabled(False)
MAC = []


def hook(m, i, o):
    if isinstance(m, nn.Conv2d):
        MAC.append(o.numel() * m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups))
    elif isinstance(m, nn.Linear):
        MAC.append(o.numel() * m.in_features)


def hooked(mod):
    return [m.register_forward_hook(hook) for m in mod.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def count(fn):
    MAC.clear(); out = fn(); return sum(MAC), out


res = {}
# ---------------------------------------------------------------- proposal network (partition 0)
cwd = os.getcwd(); os.chdir(C.MC); sys.path.insert(0, C.MC)
from pyramid_det import PyramidDet
import pyramid_ats as PA
from pyramid_ats import load_ckpt
run = C.prop_run(0)
A = json.load(open(os.path.join(run, "history.json")))["args"]; sel = json.load(open(os.path.join(run, "selection.json")))
K = len(json.load(open("mtsd_allsl.json"))["meta"]["classes"])
m = PyramidDet(K, trunk=A["trunk"], sparse_patch=A["sparse_patch"], trunk_weights=A.get("trunk_weights"))
load_ckpt(m, os.path.join(run, os.path.basename(sel["best_path"].replace("\\", "/"))), "cpu")
os.chdir(cwd)
m.eval().float(); hooked(m)
x = m.linear_transform(torch.zeros(1, 3, 960, 1280))
H, W = x.shape[-2:]
DENSE, SPARSE = PA.DENSE, PA.SPARSE
macs_maps, maps = count(lambda: m.level_maps(x, DENSE))
per_level = {}
for k in DENSE:
    mk, _ = count(lambda: m.level_maps(x, [k])); per_level[str(PA.LEVELS[k])] = mk
fused = m.fused_grid({k: (v[0].float(), v[1]) for k, v in maps.items()}, H, W)
macs_pos, o = count(lambda: m.pos_head(fused))
macs_q, lq = count(lambda: m.log_q_grid(fused))
macs_hmaps, _ = count(lambda: {k: m.head(maps[k][0].float()) for k in DENSE})
# sparse level: trunk + head on one patch around one sample, per level
sp = {}
for k in SPARSE:
    cen = torch.tensor([[0.0, H / 2, W / 2]])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        sp[str(PA.LEVELS[k])], _ = count(lambda: m.sparse_head(x, cen, k))
feats = torch.zeros(1, m.head.c3.out_channels)
macs_cls, _ = count(lambda: m.heads(feats))
res["proposals"] = dict(frame=[int(H), int(W)], dense_levels=[PA.LEVELS[k] for k in DENSE], sparse_levels=[PA.LEVELS[k] for k in SPARSE],
                 trunk_dense_gmac=macs_maps / 1e9, trunk_per_level_gmac={k: v / 1e9 for k, v in per_level.items()},
                 pos_head_mmac=macs_pos / 1e6, scale_mlp_mmac=macs_q / 1e6, grid=list(o.shape[-2:]),
                 window_head_dense_maps_gmac=macs_hmaps / 1e9, sparse_patch_per_window_mmac={k: v / 1e6 for k, v in sp.items()},
                 cls_reg_per_window_kmac=macs_cls / 1e3,
                 params_M=sum(p.numel() for p in m.parameters()) / 1e6)
print(json.dumps(res["proposals"], indent=1), flush=True)

# ---------------------------------------------------------------- templates (partition 0, jitter-trained YOLOv8s-feature)
import tmpl30_export as X
from tmpl30_yolo import YoloFront
npz = os.path.join(HERE, C.ROOT, "k0", "templates_jit.npz")          
if not os.path.exists(npz):
    X.export_templates(npz[:-4] + ".pt", npz)
mu, Wc, fits = X.load_templates_npz(npz)
fe = YoloFront(0).float(); hooked(fe)
crop = torch.zeros(1, 3, 160, 160)
macs_front, Fm = count(lambda: fe(crop))
Cin = Fm.shape[1]; Cout = Wc.shape[0] if Wc.shape[1] == Cin else Wc.shape[1]
proj = Fm.shape[2] * Fm.shape[3] * Cin * Cout
res["template_front"] = dict(trunk_gmac=macs_front / 1e9, map=list(Fm.shape[1:]), projection_mmac=proj / 1e6, channels_out=int(Cout),
                             projected_kB=Fm.shape[2] * Fm.shape[3] * Cout * 2 / 1e3)
Fp = torch.zeros(1, Cout, Fm.shape[2], Fm.shape[3])
fam = {}
for name, fit in zip(X.FAMILIES, fits):
    fit.float(); hooked(fit.reg)
    p = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    if hasattr(fit.space, "ph"):
        pass
    try:
        macs_reg, _ = count(lambda: fit.predict(Fp, p))
    except Exception as e:
        macs_reg = None; print(name, "predict failed:", repr(e)[:200])
    Cp, P = fit.app.shape
    D = Cp * P; k = fit.app.Us.shape[1]
    it = (macs_reg or 0) + 2 * D * k + 4 * D
    fam[name] = dict(points=int(P), channels=int(Cp), k=int(k), regressor_mmac=(macs_reg or 0) / 1e6, pca_mmac=2 * D * k / 1e6,
                     sample_mmac=4 * D / 1e6, iteration_mmac=it / 1e6, reg_params_M=sum(q.numel() for q in fit.reg.parameters()) / 1e6)
res["families"] = fam
print(json.dumps(res["template_front"], indent=1), json.dumps(fam, indent=1), flush=True)

# ---------------------------------------------------------------- reader: COCO YOLOv8s trunk (layers 0-4), 2x 64-px patch
from tmpl30_reader2 import Reader3
rd = Reader3(0, ft=2, up=2, weights="coco").float().eval(); hooked(rd)
macs_rd, _ = count(lambda: rd(torch.zeros(1, 3, 64, 64)))
res["reader_coco"] = dict(gmac=macs_rd / 1e9, params_M=sum(q.numel() for q in rd.parameters()) / 1e6)
print(json.dumps(res["reader_coco"]), flush=True)

# ---------------------------------------------------------------- full-image YOLOv8s on the same frame
try:
    os.chdir(C.MC)
    from ultralytics import YOLO
    y = YOLO(os.path.join(C.MC, "weights", "yolo", "yolov8s.pt")).model.float().eval()
    os.chdir(cwd); hooked(y)
    macs_y, _ = count(lambda: y(torch.zeros(1, 3, 960, 1280)))
    res["yolov8s_full"] = dict(gmac=macs_y / 1e9, params_M=sum(q.numel() for q in y.parameters()) / 1e6, note="COCO head (80 classes)")
except Exception as e:
    os.chdir(cwd); res["yolov8s_full"] = dict(error=repr(e)[:300])
print(json.dumps(res["yolov8s_full"]), flush=True)
json.dump(res, open(os.path.join(HERE, "pipeline_macs.json"), "w"), indent=1)
