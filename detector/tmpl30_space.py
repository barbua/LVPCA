"""Feature-patch space with an explicit mask (ellipse for round signs, full box for rectangles).
Same sampling / normalization as LVPCA feat_aam.FeatSpace; 26x24 grid over the box."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tmpl30_common as C
sys.path.insert(0, C.LVPCA)
import feat_aam as FA

PH, PW = FA.PH, FA.PW


class Space(torch.nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", torch.tensor(np.asarray(mask), dtype=torch.bool))
        iy, ix = np.nonzero(np.asarray(mask))
        self.register_buffer("u", torch.tensor((ix + 0.5) / PW - 0.5, dtype=torch.float32))
        self.register_buffer("v", torch.tensor((iy + 0.5) / PH - 0.5, dtype=torch.float32))
        self.ph, self.pw, self.P, self.margin = PH, PW, int(np.asarray(mask).sum()), 0.0

    sample = FA.FeatSpace.sample
    normalize = staticmethod(FA.FeatSpace.normalize)
    to_image = FA.FeatSpace.to_image
