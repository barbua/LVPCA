"""Fit everything that sees training data for one CV split: python build_split_models.py K
pixel photometric PCA (fit+val crops) -> LS targets (fit/val/heldout/test) -> DINOv3 channel PCA + feature maps
-> feature PCA / conv AE. Writes outputs/splits/k{K}/ and appends a row to outputs/splits/split_models_summary.csv."""
import os, sys, time, json
k = int(sys.argv[1]); os.environ["LVPCA_SPLIT"] = str(k)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, torch
import splits, config as C
from photometric_pca import sign_mask, to_masked, fit_basis


def pixel_pca():
    ix = splits.indices(k); rows = np.sort(np.concatenate([ix["fit"], ix["val"]]))
    X = np.load(os.path.join(splits.OUT, "crops.npy"))[rows].astype(np.float64) / 255
    n, H, W, _ = X.shape; mask = sign_mask(H, W)
    mu, U, ev = fit_basis(to_masked(X, mask))
    np.savez_compressed(splits.path("sign40_photometric_pca_model.npz"), mask=mask, mean=mu.astype(np.float32),
                        components=U.transpose(2, 0, 1).astype(np.float32), eigenvalues=ev.astype(np.float32),
                        patch_shape=np.array([H, W, 3]), pixel_scale=np.float32(1 / 255), label=C.LABEL, n_train=n,
                        train_rows=rows)
    return float(ev[:20].sum() / ev.sum())


def targets():
    import aam_model
    from aam_model import AAM, load_split, ls_target, box_iou
    aam = AAM(k=20); T = {}; iou = {}
    aam_m = None
    if C.LS_MARGIN > 0:              # margin-band model (fit + inner-val signs at annotated boxes) for the target LS fit
        import margin_band
        Is, Bs = zip(*[load_split(sp) for sp in ("fit", "val")])
        aam_m = AAM(k=20, model_path=margin_band.build_margin_model(torch.cat(Is), torch.cat(Bs), C.LS_MARGIN,
                                                                     splits.path("margin_pca_model.npz")))
    lsc = lambda a, I, B: torch.cat([ls_target(a, I[i:i + 256], B[i:i + 256]) for i in range(0, len(I), 256)])
    for sp in ["fit", "val", "heldout", "test"]:
        I, B = load_split(sp)
        gt = aam.gt_state(I, B); ls = lsc(aam, I, B)
        T[sp] = dict(gt=gt.cpu(), ls=ls.cpu())
        if aam_m is not None:        # target pose from the margin fit; appearance completed with the plain model
            pose = lsc(aam_m, I, B)[:, :4]
            T[sp]["ls_plain"] = T[sp]["ls"]; T[sp]["ls"] = aam.complete(I, pose).cpu()
            iou[sp + "_plain"] = float(box_iou(ls[:, :4], gt[:, :4]).mean())
            iou[sp + "_plain_lt05"] = float((box_iou(ls[:, :4], gt[:, :4]) < 0.5).float().mean())
            iou[sp + "_lt05"] = float((box_iou(pose, gt[:, :4]) < 0.5).float().mean())
        iou[sp] = float(box_iou(T[sp]["ls"][:, :4].to(gt.device), gt[:, :4]).mean())
    torch.save(T, splits.path("aam_targets.pt"))
    return iou


def features():
    import feat_aam
    fm = feat_aam.build_feature_maps(); ev = fm["eigenvalues"]
    space, pca, ae = feat_aam.build_appearance_models(log=lambda m: None, with_ae=C.DATASET == "sign40")
    D, space, pca, ae = feat_aam.load_appearance_models()
    unexpl = {}
    with torch.no_grad():
        for sp in ["heldout", "test"]:
            N = feat_aam.aligned_patches(space, *D[sp])
            unexpl[sp] = {"pca": float((N - pca(N)).pow(2).mean()),
                          "ae": float((N - ae(N)).pow(2).mean()) if ae is not None else float("nan")}
    return float(ev[:feat_aam.NCH].sum() / ev.sum()), float(pca.ev[:20].sum() / pca.ev.sum()), unexpl


if __name__ == "__main__":
    t0 = time.time()
    v_pix = pixel_pca(); t1 = time.time()
    iou = targets(); t2 = time.time()
    v_ch, v_fpca, un = features(); t3 = time.time()
    row = dict(split=k, pixel_pca_var_k20=v_pix, channel_pca_var_32=v_ch, feat_pca_var_k20=v_fpca,
               **{f"ls_iou_ann_{s}": v for s, v in iou.items()},
               **{f"unexplained_{m}_{s}": un[s][m] for s in un for m in ("pca", "ae")},
               sec_pca=t1 - t0, sec_targets=t2 - t1, sec_features=t3 - t2)
    json.dump(row, open(splits.path("split_models.json"), "w"), indent=1)
    print(json.dumps(row))
