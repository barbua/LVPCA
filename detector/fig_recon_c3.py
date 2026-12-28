"""Figure fig_recon.png: aligned 40x40 test patches (partition 0, correct-family fits with IoU >= 0.5, best per sign)
and their reconstruction from the 20 transmitted coefficients of a per-family pixel PCA fitted on training-image crops.
Inputs: tmpl30_yolo_c3/k0/greedy_test_all*.npz, recon_codes_p3.npz (from recon_codes_p3.py)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

os.environ.setdefault('TMPL30_VER', '_c3'); os.environ.setdefault('PROP_RUNS', 'props_runs_coco')
sys.path.insert(0, os.getcwd())

import tmpl30_common as TC

# Load detection results
z = np.load('tmpl30_yolo_c3/k0/greedy_test_all.npz')
lp = np.load('tmpl30_yolo_c3/k0/greedy_test_all_lpycf2.npz')

classes_json = json.load(open(os.path.join(TC.MC, 'mtsd_allsl.json')))
names = classes_json['meta']['classes']
TV = json.load(open(os.path.join(TC.MC, 'det_targets_allsl.json')))['val']
HW = TC.image_sizes()

def iou(a, b):
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    I = max(0, y1 - y0) * max(0, x1 - x0)
    ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return I / (ar(a) + ar(b) - I)

d = 0
img = z[f'd{d}_img']
keys = z['keys']
fam = z[f'd{d}_fam']
fb = z[f'd{d}_fit_box']
anc = z[f'd{d}_anchor']
L = lp[f'd{d}_lp']

rows = []
for n in range(len(img)):
    k = str(keys[img[n]])
    g = np.array(TV[k]['gt'], float).reshape(-1, 5)
    if not len(g):
        continue
    box = fb[n, fam[n]]
    ious = [iou(box, gg[:4]) for gg in g]
    j = int(np.argmax(ious))
    rows.append(dict(n=n, key=k, gcls=int(g[j, 4]), gfam=int(TC.FAMILY[int(g[j, 4])]),
                     fam=int(fam[n]), iou_fit=ious[j], iou_anc=iou(anc[n], g[j, :4]),
                     pred=int(L[n].argmax()), prob=float(np.exp(L[n].max())), gbox=g[j, :4]))

R = pd.DataFrame(rows)
Rs = R[(R.fam == R.gfam) & (R.iou_fit >= 0.5)].copy()
Rs['gk'] = Rs.key + '_' + Rs.gbox.apply(lambda b: '_'.join(f'{v:.1f}' for v in b))
sel_ = Rs.sort_values('iou_fit', ascending=False).drop_duplicates('gk')

# Load reconstruction codes
Z = np.load('recon_codes_c3.npz')
Xtr, Ptr, Ftr = Z['train_codes'], Z['train_patches'].reshape(len(Z['train_codes']), -1) / 255., Z['train_fam']
Xte, Pte, Fte = Z['test_codes'], Z['test_patches'].reshape(len(Z['test_codes']), -1) / 255., Z['test_fam']
cls_te = Z['test_cls']

def ridge_fit(X, Y, lam):
    Xa = np.c_[X, np.ones(len(X))]
    A = Xa.T @ Xa
    A[:-1, :-1] += lam * np.eye(X.shape[1])
    return np.linalg.solve(A, Xa.T @ Y)

def ridge_pred(B, X):
    return np.c_[X, np.ones(len(X))] @ B

lams = [0.1, 1, 10, 100, 1000]
pca = {}
recon = np.zeros_like(Pte)
rec_mean = np.zeros_like(Pte)

for f in range(3):
    mtr = Ftr == f
    mte = Fte == f
    Y = Ptr[mtr]
    mu = Y.mean(0)
    U, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
    V = Vt[:20]
    pca[f] = (mu, V)
    rec_mean[mte] = mu
    codes16 = ((Pte[mte] - mu) @ V.T).astype(np.float16)
    recon[mte] = (mu + codes16.astype(np.float64) @ V).clip(0, 1)

r2_all = 1 - ((recon - Pte) ** 2).sum() / ((Pte - rec_mean) ** 2).sum()
rmse_all = np.sqrt(((recon - Pte) ** 2).mean(1)).mean()
r2_f = {f: 1 - ((recon[Fte == f] - Pte[Fte == f]) ** 2).sum() / ((Pte[Fte == f] - rec_mean[Fte == f]) ** 2).sum() for f in range(3)}

print('signs', len(Pte), 'per family', [int((Fte == f).sum()) for f in range(3)])
print('R2 all %.3f' % r2_all, 'RMSE %.4f' % rmse_all, 'R2 per family', {f: round(v, 3) for f, v in r2_f.items()})
def pick_ex(f, n):
    idxs = np.nonzero(Fte == f)[0]
    seen = []
    out = []
    for i_ in idxs:
        if cls_te[i_] not in seen:
            seen.append(cls_te[i_])
            out.append(i_)
        if len(out) == n:
            break
    return out

blocks = [('round signs', pick_ex(0, 8)),
          ('white rectangular signs and yellow plates', pick_ex(1, 4) + pick_ex(2, 4))]

plt.close('all')

fig, axs = plt.subplots(4, 8, figsize=(7.2, 3.62),
                         gridspec_kw=dict(hspace=0.05, wspace=0.06))

for bi, (title, ids) in enumerate(blocks):
    for c_, i_ in enumerate(ids):
        for rr, arrv in enumerate([Pte, recon]):
            a = axs[2 * bi + rr, c_]
            a.imshow(arrv[i_].reshape(40, 40, 3), interpolation='nearest')
            a.set_xticks([])
            a.set_yticks([])
    axs[2 * bi, 0].set_ylabel('aligned\npatch', fontsize=6, rotation=0, ha='right', va='center')
    axs[2 * bi + 1, 0].set_ylabel('from the\n20 coefficients', fontsize=6, rotation=0, ha='right', va='center')

fig.subplots_adjust(left=0.12, right=0.995, top=0.945, bottom=0.05)

for a in axs[2:].ravel():
    p_ = a.get_position()
    a.set_position([p_.x0, p_.y0 - 0.04, p_.width, p_.height])

for bi, (title, _) in enumerate(blocks):
    p_ = axs[2 * bi, 0].get_position()
    fig.text(p_.x0, p_.y1 + 0.012, title, fontsize=7, weight='bold')

fig.savefig(os.path.join('paper_results_c3', 'fig_recon.png'), dpi=300)