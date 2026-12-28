"""Figure 8 (fig8_examples.png): detections on partition 0 test images, YOLOv8s templates (jittered crops),
COCO YOLOv8s reader (2 layers tuned), heads-retrained proposal network (TMPL30_VER=_p3).
Two correctly read signs per family whose IoU gain (fit - window) is closest to the family median."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, re
os.environ.setdefault('TMPL30_VER', '_c3'); os.environ.setdefault('PROP_RUNS', 'props_runs_coco')
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, os.getcwd())
import tmpl30_common as TC

# Load detection results (ranked/all mode, partition 0)
z = np.load('tmpl30_yolo_c3/k0/greedy_test_all.npz')
lp = np.load('tmpl30_yolo_c3/k0/greedy_test_all_lpycf2.npz')

cl = pd.read_csv(os.path.join(RP.MC, "labels", "allsl_classes.csv"))
names = cl.name.tolist()
TV = json.load(open(os.path.join(TC.MC, 'det_targets_allsl.json')))['val']
HW = TC.image_sizes()


def short(n):
    if n == 'EMPTY':
        return 'bg'
    m = re.search(r'limit-(led-)?(\d+)', n)
    return (m.group(2) if m else n) + (' plate' if n.startswith('complementary') else '')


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
R['gain'] = R.iou_fit - R.iou_anc

ok = R[(R.iou_fit >= 0.8) & (R.pred == R.gcls) & (R.fam == R.gfam)]

pick = []
for f in range(3):
    sub = ok[ok.gfam == f].copy()
    med = sub.gain.median()
    sub['dm'] = (sub.gain - med).abs()
    sub = sub.sort_values('dm').drop_duplicates('key')
    pick += list(sub.head(2).itertuples())
    print('family', f, 'n', len(ok[ok.gfam == f]), 'median gain', round(med, 3), 'median start IoU', round(ok[ok.gfam == f].iou_anc.median(), 3))

famname = ['round sign', 'white rectangular sign', 'yellow plate']

fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))

for ax, p_ in zip(axs.T.ravel(), pick):
    hw = HW[p_.key]
    Aimg = np.asarray(TC.load_image(p_.key))
    g = TC.lb_to_orig(p_.gbox, hw)
    a_ = TC.lb_to_orig(anc[p_.n], hw)
    f_ = TC.lb_to_orig(fb[p_.n, fam[p_.n]], hw)
    allb = np.stack([g, a_, f_])
    cy, cx = (allb[:, 0].min() + allb[:, 2].max()) / 2, (allb[:, 1].min() + allb[:, 3].max()) / 2
    s = max(allb[:, 2].max() - allb[:, 0].min(), allb[:, 3].max() - allb[:, 1].min()) * 1.5
    y0, x0 = int(max(0, cy - s / 2)), int(max(0, cx - s / 2))
    y1, x1 = int(min(Aimg.shape[0], cy + s / 2)), int(min(Aimg.shape[1], cx + s / 2))
    ax.imshow(Aimg[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    for b, st, c, lw in [(g, '-', '#f5c518', 1.0), (a_, '--', 'white', 1.2), (f_, '-', '#1f5fa8', 1.8)]:
        ax.add_patch(Rectangle((b[1], b[0]), b[3] - b[1], b[2] - b[0], fill=False, ls=st, ec=c, lw=lw))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"read: {short(names[p_.pred])} (p = {p_.prob:.2f})\nIoU {p_.iou_anc:.2f} → {p_.iou_fit:.2f}",
                 fontsize=7, loc='left')

for j in range(3):
    axs[0, j].text(0, 1.30, famname[j], transform=axs[0, j].transAxes, fontsize=8, weight='bold')

hs = [Line2D([], [], color='white', ls='--', lw=1.2, marker=None),
      Line2D([], [], color='#1f5fa8', lw=1.8),
      Line2D([], [], color='#f5c518', lw=1.0)]
leg = fig.legend(hs, ['proposal window', 'template fit', 'annotation'],
                 loc='lower center', ncol=3, frameon=True, fontsize=7, bbox_to_anchor=(0.5, 0.0))
leg.get_frame().set_facecolor('#555555')
[t.set_color('white') for t in leg.get_texts()]

fig.subplots_adjust(top=0.86, bottom=0.08, hspace=0.45, wspace=0.12)
fig.savefig(os.path.join('paper_results_c3', 'fig8_examples.png'), dpi=300)
