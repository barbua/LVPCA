"""Iteration ablation, per partition and number of fitting iterations T: cut the 64x64 reader patches at the fitted boxes
(from the original image, as tmpl30_patches.py), apply the saved COCO YOLOv8s reader of the paper's detector
(ITERS_ROOT, default tmpl30_yolo_c, k{k}/greedy_readerycf2.pt; unchanged, trained on 20-iteration refinements), re-fit the 'full' fusion on the
held-out candidates and evaluate on the test set exactly as native_eval.py (tau_s chosen by held-out mAP).
Usage: python iters_eval.py SPLIT T [T ...]   (gpu env; reads/writes ./iters/k{k}/; writes ./iters/results/sp{k}_s{T}.json)
GMAC per refinement: 0.756 (trunk on the 2x crop) + 0.0066 (channel projection) + 3 x T x 0.02255 (template iterations)
+ 0.170 (reader) = 0.933 + 0.0677 T; per frame 20.71 + refinements x that.
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, collections, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_bytes as B
import native_eval as NE
import native_common as N
C = N.C
IT = os.path.join(os.getcwd(), "iters"); P3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("ITERS_ROOT", "tmpl30_yolo_c"))


def gmac_ref(T):
    return 0.756 + 0.0066 + 3 * T * 0.02255 + 0.170


def cut(k, set_, T):
    out = os.path.join(IT, f"k{k}", f"greedy_{set_}_s{T}_rgb.npz")
    if os.path.exists(out):
        return
    z = np.load(os.path.join(IT, f"k{k}", f"greedy_{set_}_s{T}.npz")); keys = z["keys"]; img = z["d0_img"]
    box = z["d0_fit_box"][np.arange(len(img)), z["d0_fam"]]; arr = np.zeros((len(img), 64, 64, 3), np.uint8)
    def work(i):
        A = np.asarray(C.load_image(str(keys[i]))); idx = np.nonzero(img == i)[0]; hw = N.HW[str(keys[i])]
        return idx, [N.patch(A, C.lb_to_orig(box[j], hw), 64, 1.25) for j in idx]
    with ThreadPoolExecutor(12) as ex:
        for idx, ps in ex.map(work, np.unique(img)):
            arr[idx] = np.stack(ps)
    np.savez(out, d0_rgb=arr)


_reader = {}
def apply_reader(k, set_, T):
    out = os.path.join(IT, f"k{k}", f"greedy_{set_}_s{T}_lpycf2.npz")
    if os.path.exists(out):
        return
    if k not in _reader:
        import native_reader as NR
        m = NR.Reader3(k, size=64, ft=2, up=2, weights="coco").to("cuda")
        m.load_state_dict(torch.load(os.path.join(P3, f"k{k}", "greedy_readerycf2.pt"), weights_only=False)["state_dict"]); m.eval(); _reader.clear(); _reader[k] = m
    m = _reader[k]; x = torch.from_numpy(np.load(os.path.join(IT, f"k{k}", f"greedy_{set_}_s{T}_rgb.npz"))["d0_rgb"]).to("cuda").permute(0, 3, 1, 2)
    with torch.no_grad():
        lp = torch.cat([torch.log_softmax(m(x[j:j + 256].float() / 255), 1) for j in range(0, len(x), 256)]).cpu().numpy()
    np.savez(out, d0_lp=lp)


def load(k, set_, T):
    z = np.load(os.path.join(IT, f"k{k}", f"greedy_{set_}_s{T}.npz")); zl = np.load(os.path.join(IT, f"k{k}", f"greedy_{set_}_s{T}_lpycf2.npz"))
    fam = z["d0_fam"]; fb = z["d0_fit_box"]
    return [dict(keys=z["keys"], n_img=len(z["keys"]), img=z["d0_img"], round=z["d0_round"], box=fb[np.arange(len(fam)), fam], fam=fam,
                 o=z["d0_o"], lq=z["d0_lq"], pi=z["d0_pi"], s=z["d0_s"], mult=z["d0_mult"], lp=zl["d0_lp"], E0=z["d0_E0"], ET=z["d0_ET"],
                 drift=z["d0_drift"], iou_move=z["d0_iou_move"])]


def run(k, T):
    for s in ("heldout", "test"):
        cut(k, s, T); apply_reader(k, s, T)
    H = load(k, "heldout", T)[0]; Tst = load(k, "test", T)
    yh = B.det_labels(H["keys"], H["img"], H["box"], B.TG["train"]); m = B.fit_fusion(H, yh)
    gh, ih, lh = B.gts_of(H["keys"], B.TG["train"]); gt_, it_, lt = B.gts_of(Tst[0]["keys"], B.TG["val"])
    ngt = collections.Counter(int(c) for gg in gt_ for c in gg[:, 4].tolist())
    freq = [c for c in range(1, B.NC) if ngt[c] >= 10]; rare = [c for c in range(1, B.NC) if 0 < ngt[c] < 10]
    res = {"split": k, "steps": T, "gmac_per_refinement": gmac_ref(T), "taus": {}}
    for tau in B.TAUS:
        kh = B.prefix_mask(H, tau); dh, _ = B.detections(m, H, kh)
        top = [(float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if len(d["scores"]) else (0.0, 0) for d in dh]
        _, timg = B.best_tau(top, lh); hm = NE.metrics(dh, gh, ih, lh, timg, freq, rare)
        dr, nref = [], []
        for e in Tst:
            kt = B.prefix_mask(e, tau); nref.append(kt.sum() / e["n_img"]); dr.append(NE.metrics(B.detections(m, e, kt)[0], gt_, it_, lt, timg, freq, rare))
        t = {q: float(np.mean([d[q] for d in dr])) for q in dr[0]}; t["refinements_per_image"] = float(np.mean(nref))
        t["gmac_per_frame"] = 20.71 + t["refinements_per_image"] * gmac_ref(T)
        res["taus"][str(tau)] = {"tau_img": timg, "heldout_mAP": hm["mAP"], "test": t}
    res["heldout_tau"] = max(res["taus"], key=lambda q: res["taus"][q]["heldout_mAP"])
    os.makedirs(os.path.join(IT, "results"), exist_ok=True); json.dump(res, open(os.path.join(IT, "results", f"sp{k}_s{T}.json"), "w"), indent=1)
    t = res["taus"][res["heldout_tau"]]["test"]
    print(f"split {k} T={T} tau_s {res['heldout_tau']}: mAP {t['mAP']:.4f} recall {t['box_recall']:.4f} cls err {t['class_error_signal']:.4f} "
          f"refin {t['refinements_per_image']:.2f} GMAC {t['gmac_per_frame']:.1f}", flush=True)


if __name__ == "__main__":
    for T in sys.argv[2:]:
        run(int(sys.argv[1]), int(T))
