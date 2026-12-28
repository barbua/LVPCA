"""Shared template fitting with optional re-cropping ("re-centering the fovea").

The family templates are trained on 160-px context crops placed and zoomed from the annotation box (sign geometric-mean
size -> C.TARGET px at the crop center). A proposal anchor that is off-center or the wrong size puts the sign at another
position / zoom in the crop, which the features (in particular the stride-8 YOLO trunk) do not represent equivariantly.
Refiner therefore (pass 0) fits all three families from the anchor in the anchor-placed crop, then (passes 1..recrop)
re-cuts, per family, a crop placed and zoomed from that family's current fitted box and fits again from it.
recrop = 0 reproduces the original single-crop refinement exactly.

    R = Refiner(fe, MU, W, FITS, steps=20, recrop=1)
    out = R(images, boxes_orig)      # images: list of HxWx3 uint8 originals; boxes_orig (B,4) [y0,x0,y1,x1] original px
    out: E0 (B,3) energy at the anchor (crop 0); ET (B,3) energy at the final pose (final crop of each family);
         drift / iou_move (B,3) final pose vs anchor, measured in crop-0 coordinates; step (B,3) last step norm;
         box (B,3,4) fitted boxes in original px; fam (B,) lowest-ET family; Fm0 / pose0 (crop-0 features and final poses
         mapped into crop 0, for feature-patch readers).
"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import sys
import numpy as np, torch
import tmpl30_common as C
if C.LVPCA not in sys.path:
    sys.path.insert(0, C.LVPCA)
import feat_aam as FA
from tmpl30_space import Space
from aam_model import box_iou


def load_fits(ck, dev):
    fits = []
    for fname in C.FAMILIES:
        f = ck["families"][fname]; space = Space(f["mask"]).to(dev)
        pca = FA.PCAAppearance(torch.randn(f["pca"]["ev"].shape[0], *f["pca_shape"], device=dev)); pca.load_state_dict(f["pca"]); pca.to(dev)
        fit = FA.FeatFitter(space, pca, "cnn").to(dev); fit.reg.load_state_dict(f["reg"]); fit.eval(); fits.append(fit)
    return fits


def orig_to_crop_pose(box, f, org):
    """[y0,x0,y1,x1] original px -> [cx,cy,log w,log h] in the crop with scale f and origin org."""
    box = np.asarray(box, np.float64)
    cx = ((box[..., 1] + box[..., 3]) / 2 - org[0]) * f; cy = ((box[..., 0] + box[..., 2]) / 2 - org[1]) * f
    w = np.maximum(box[..., 3] - box[..., 1], 1e-3) * f; h = np.maximum(box[..., 2] - box[..., 0], 1e-3) * f
    return np.stack([cx, cy, np.log(w), np.log(h)], -1).astype(np.float32)


class Refiner:
    def __init__(self, fe, MU, W, fits, steps=20, recrop=0, dev="cuda", bs=32):
        self.fe, self.MU, self.W, self.fits, self.steps, self.recrop, self.dev, self.bs = fe, MU, W, fits, steps, recrop, dev, bs

    @torch.no_grad()
    def features(self, crops):
        out = []
        for c0 in range(0, len(crops), self.bs):
            I = torch.from_numpy(np.stack(crops[c0:c0 + self.bs])).to(self.dev).permute(0, 3, 1, 2).float() / 255
            out.append(torch.einsum("bchw,kc->bkhw", self.fe(I).float() - self.MU[None, :, None, None], self.W))
        return torch.cat(out)

    @torch.no_grad()
    def run(self, fit, Fm, p0):
        p = p0; d = torch.zeros_like(p0)
        for _ in range(self.steps):
            p, d = fit.step(Fm, p)
        return p, d

    @torch.no_grad()
    def __call__(self, images, boxes_orig):
        B, dev = len(images), self.dev
        cut = [C.context_crop(images[n], boxes_orig[n]) for n in range(B)]
        info0 = [(c[2], c[3]) for c in cut]
        Fm0 = self.features([c[0] for c in cut])
        b = torch.as_tensor(np.stack([c[1] for c in cut]), device=dev)
        p0 = torch.stack([b[:, 0], b[:, 1], b[:, 2].log(), b[:, 3].log()], 1)
        E0, ET, ST, BOX = [], [], [], []
        for fit in self.fits:
            E0.append(fit.residual(Fm0, p0).pow(2).mean((1, 2)))
            p, d = self.run(fit, Fm0, p0); Fm, info = Fm0, info0
            box = np.stack([C.crop_pose_to_orig(p[n].cpu().numpy(), *info[n]) for n in range(B)])
            for _ in range(self.recrop):
                cut = [C.context_crop(images[n], box[n]) for n in range(B)]
                info = [(c[2], c[3]) for c in cut]; Fm = self.features([c[0] for c in cut])
                bb = torch.as_tensor(np.stack([c[1] for c in cut]), device=dev)
                p, d = self.run(fit, Fm, torch.stack([bb[:, 0], bb[:, 1], bb[:, 2].log(), bb[:, 3].log()], 1))
                box = np.stack([C.crop_pose_to_orig(p[n].cpu().numpy(), *info[n]) for n in range(B)])
            ET.append(fit.residual(Fm, p).pow(2).mean((1, 2))); ST.append(d.norm(dim=1)); BOX.append(box)
        BOX = np.stack(BOX, 1)                                                     # (B,3,4) original px
        pose0 = torch.as_tensor(np.stack([orig_to_crop_pose(BOX[n], *info0[n]) for n in range(B)]), device=dev)   # (B,3,4) crop 0
        ET_ = torch.stack(ET, 1)
        out = dict(E0=torch.stack(E0, 1), ET=ET_, step=torch.stack(ST, 1), fam=ET_.argmin(1),
                   drift=torch.stack([FA.pose_error(pose0[:, q], p0) for q in range(3)], 1),
                   iou_move=torch.stack([box_iou(pose0[:, q], p0) for q in range(3)], 1))
        out = {k: v.cpu().numpy() for k, v in out.items()}
        out.update(box=BOX, Fm0=Fm0, pose0=pose0)
        return out
