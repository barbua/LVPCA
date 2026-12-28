"""Family masks on the canonical frame (u, v in [-1/2, 1/2]^2) for any grid size, and digit-blind variants.
Regions were chosen from the between-class differences of the class-mean sign patches (fig_novel_masks.png)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import numpy as np


def grid(ph, pw):
    v, u = np.meshgrid((np.arange(ph) + 0.5) / ph - 0.5, (np.arange(pw) + 0.5) / pw - 0.5, indexing="ij")
    return u, v


def family_mask(fam, ph, pw):
    """Round signs: inscribed ellipse; white and yellow: full box (as tmpl30_train.py / fam_fit.py)."""
    u, v = grid(ph, pw)
    return ((2 * u) ** 2 + (2 * v) ** 2 <= 1.0) if fam == 0 else np.ones((ph, pw), bool)


DIGITS = {0: ("disk", 0.62),                        # round: inner disk of radius 0.62 (fraction of the ellipse radius)
          1: ("rect", 0.44, -0.04, 0.40),           # white: |u| < 0.44, -0.04 < v < 0.40 (the number under SPEED LIMIT)
          2: ("rect", 0.44, -0.35, 0.10)}           # yellow plate: |u| < 0.44, -0.35 < v < 0.10 (the number above the unit)


def digitless(fam, ph, pw):
    u, v = grid(ph, pw); m = family_mask(fam, ph, pw); d = DIGITS[fam]
    if d[0] == "disk":
        return m & ((2 * u) ** 2 + (2 * v) ** 2 >= d[1] ** 2)
    return m & ~((np.abs(u) < d[1]) & (v > d[2]) & (v < d[3]))
