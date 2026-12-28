"""Export / import the 30-class family templates and readers as plain .npz arrays (no pickles).

templates.npz keys: chan_mean (192,), chan_W (32,192), and per family F in {round, white, yellow}:
  F/mask (26,24) bool, F/pca/<buffer> (mu, Us, sigma, A, ev), F/pca_shape (2,), F/reg/<param> (CNN regressor).
reader_{aligned,unaligned}.npz keys: sd/<param> (Reader state dict), epoch, val_nll.
Usage: python tmpl30_export.py SPLIT [--yolo]   (writes tmpl30/k{k}/*.npz next to the .pt files and checks the round trip;
--yolo: tmpl30_yolo/k{k}/templates_jit.npz and greedy_reader{y,yf,ycf2,yd}.npz, see export_yolo / load_reader3_npz)
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = ["round", "white", "yellow"]


def export_templates(pt, out):
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    a = {"chan_mean": ck["chan_mean"].numpy(), "chan_W": ck["chan_W"].numpy(), "split": np.array(ck["split"])}
    for f in FAMILIES:
        F = ck["families"][f]
        a[f"{f}/mask"] = np.asarray(F["mask"], bool); a[f"{f}/pca_shape"] = np.array(F["pca_shape"])
        a.update({f"{f}/pca/{k}": v.cpu().numpy() for k, v in F["pca"].items()})
        a.update({f"{f}/reg/{k}": v.cpu().numpy() for k, v in F["reg"].items()})
    np.savez(out, **a)


def load_templates_npz(path, device="cpu"):
    """-> (chan_mean, chan_W, [FeatFitter round, white, yellow]) as torch objects."""
    sys.path.insert(0, HERE)
    import tmpl30_common as C
    sys.path.insert(0, C.LVPCA)
    import feat_aam as FA
    from tmpl30_space import Space
    z = np.load(path)
    fits = []
    for f in FAMILIES:
        space = Space(z[f"{f}/mask"]).to(device)
        pca_sd = {k.split("/")[-1]: torch.tensor(z[k]) for k in z.files if k.startswith(f"{f}/pca/")}
        pca = FA.PCAAppearance(torch.randn(pca_sd["ev"].shape[0], *[int(s) for s in z[f"{f}/pca_shape"]]))
        pca.load_state_dict(pca_sd); pca.to(device)
        fit = FA.FeatFitter(space, pca, "cnn").to(device)
        fit.reg.load_state_dict({k[len(f"{f}/reg/"):]: torch.tensor(z[k]) for k in z.files if k.startswith(f"{f}/reg/")})
        fit.eval(); fits.append(fit)
    return torch.tensor(z["chan_mean"]).to(device), torch.tensor(z["chan_W"]).to(device), fits


def export_reader(pt, out):
    r = torch.load(pt, map_location="cpu", weights_only=False)
    np.savez(out, epoch=np.array(r["epoch"]), val_nll=np.array(r["val_nll"]), **{f"sd/{k}": v.numpy() for k, v in r["state_dict"].items()})


def load_reader_npz(path, device="cpu"):
    sys.path.insert(0, HERE)
    from tmpl30_reader import Reader
    z = np.load(path); m = Reader()
    m.load_state_dict({k[3:]: torch.tensor(z[k]) for k in z.files if k.startswith("sd/")}); return m.to(device).eval()


def load_reader2_npz(path, device="cpu"):
    """Greedy-detector RGB reader (tmpl30_reader2.Reader2) from greedy_reader2.npz (keys sd/<param>)."""
    sys.path.insert(0, HERE)
    from tmpl30_reader2 import Reader2
    z = np.load(path); m = Reader2()
    m.load_state_dict({k[3:]: torch.tensor(z[k]) for k in z.files if k.startswith("sd/")}); return m.to(device).eval()


YOLO_READERS = {"y": dict(ft=0, trunk="own"), "yf": dict(ft=2, trunk="own"), "ycf2": dict(ft=2, trunk="coco"), "yd": None}   # None = Reader2 (DINOv3)


def load_reader3_npz(path, split, ft=0, up=2, trunk="own", device="cpu"):
    """Single-backbone RGB reader (tmpl30_reader2.Reader3, YOLOv8s trunk layers 0-4 + head) from greedy_reader{tag}.npz.
    Building the module needs the run folder of the split's proposal network (architecture); all weights then come from the .npz."""
    sys.path.insert(0, HERE)
    from tmpl30_reader2 import Reader3
    z = np.load(path); m = Reader3(split, ft=ft, up=up, weights=trunk)
    m.load_state_dict({k[3:]: torch.tensor(z[k]) for k in z.files if k.startswith("sd/")}); return m.to(device).eval()


def export_yolo(k):
    """tmpl30_yolo/k{k}: templates_jit.pt -> templates_jit.npz; greedy_reader{y,yf,ycf2,yd}.pt -> .npz (round-trip checked)."""
    KD = os.path.join(HERE, "tmpl30_yolo", f"k{k}")
    export_templates(os.path.join(KD, "templates_jit.pt"), os.path.join(KD, "templates_jit.npz"))
    mu, W, fits = load_templates_npz(os.path.join(KD, "templates_jit.npz"))
    ck = torch.load(os.path.join(KD, "templates_jit.pt"), map_location="cpu", weights_only=False)
    err = max(float((fits[i].reg.state_dict()[n] - v).abs().max()) for i, f in enumerate(FAMILIES) for n, v in ck["families"][f]["reg"].items())
    print(f"split {k}: templates_jit.npz round trip max |diff| {err:g}", flush=True)
    for tag, cfg in YOLO_READERS.items():
        p = os.path.join(KD, f"greedy_reader{tag}.pt")
        if not os.path.exists(p):
            continue
        out = os.path.join(KD, f"greedy_reader{tag}.npz"); export_reader(p, out)
        m = load_reader2_npz(out) if cfg is None else load_reader3_npz(out, k, ft=cfg["ft"], trunk=cfg["trunk"])
        r = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
        print(f"  greedy_reader{tag}.npz round trip max |diff| {max(float((m.state_dict()[n].float() - v.float()).abs().max()) for n, v in r.items()):g}", flush=True)


if __name__ == "__main__":
    if "--yolo" in sys.argv:
        export_yolo(int(sys.argv[1])); sys.exit(0)
    k = int(sys.argv[1]); KD = os.path.join(HERE, "tmpl30", f"k{k}")
    export_templates(os.path.join(KD, "templates.pt"), os.path.join(KD, "templates.npz"))
    mu, W, fits = load_templates_npz(os.path.join(KD, "templates.npz"))
    ck = torch.load(os.path.join(KD, "templates.pt"), map_location="cpu", weights_only=False)
    err = max(float((fits[i].reg.state_dict()[n] - v).abs().max()) for i, f in enumerate(FAMILIES) for n, v in ck["families"][f]["reg"].items())
    print(f"split {k}: templates.npz round trip max |diff| {err:g}")
    for nm in ("aligned", "unaligned"):
        p = os.path.join(KD, f"reader_{nm}.pt")
        if os.path.exists(p):
            export_reader(p, os.path.join(KD, f"reader_{nm}.npz"))
            m = load_reader_npz(os.path.join(KD, f"reader_{nm}.npz")); r = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
            print(f"  reader_{nm}.npz round trip max |diff| {max(float((m.state_dict()[n] - v).abs().max()) for n, v in r.items()):g}")
