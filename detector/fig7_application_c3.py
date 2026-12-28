"""Figure 7 (fig7_application.png), with the full-image YOLOv8n added (Dec 21 2026): (a) template capture from proposal windows, partition 0;
(b) test mAP vs. arithmetic per frame for the YOLOv8s template detector (COCO YOLOv8s reader, 2 layers tuned).
Inputs: p3_tables/capture_ranked_sp0.csv, operating_points_long.csv, ranked_long.csv, yolov8s_partitions.csv.
GMAC per frame = 20.71 (proposal trunk at 3 scales + heads) + 1.14 per refinement; YOLOv8s full image 42.9 GMAC."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
FRAME, PER_REF, YOLO_GMAC = 20.71, 1.13555, 42.903936
import os
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, 'paper_results_c3') + os.sep
N8 = pd.read_csv(os.path.join(RP.YOLOV8N, 'yolov8n_partitions.csv')); N8_GMAC = 13.1
cap = pd.read_csv(T + os.path.join('p3_tables', 'capture_ranked_sp0.csv'))
c = pd.read_csv(T + 'operating_points_long.csv'); c['gmac'] = FRAME + PER_REF * c.refinements
r = pd.read_csv(T + 'arms_partitions.csv'); sel = r[r.arm == 'main'].copy(); sel['gmac'] = FRAME + PER_REF * sel.refinements
y = pd.read_csv(os.path.join(HERE, 'yolov8s_partitions.csv'))
mpl.rcParams.update({'font.size': 6, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'legend.fontsize': 6, 'figure.dpi': 150,
                     'axes.spines.top': False, 'axes.spines.right': False})
def panel_letter(ax, letter, x=-0.12, y=1.05):
    ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.42))
x = 0; xt = []; xl = []
for feat, kc, kj in [('DINOv3', 'DINOv3, centered', 'DINOv3, jittered'), ('YOLOv8s', 'YOLOv8s, centered', 'YOLOv8s, jittered')]:
    for k, col, lab in [(kc, '#b5b5b5', 'centered'), (kj, '#1f5fa8' if feat == 'YOLOv8s' else '#e08a2c', 'jittered')]:
        v = cap[(cap.templates == k) & (cap.crop == 'window')].ge08.iloc[0]
        a1.bar(x, v, width=0.7, color=col); a1.text(x, v + 0.012, f'{v:.2f}', ha='center', fontsize=6)
        if lab == 'centered':
            va = cap[(cap.templates == k) & (cap.crop == 'annotation')].ge08.iloc[0]
            a1.plot(x, va, 'o', mfc='none', mec='k', ms=5, mew=0.9)
        xt.append(x); xl.append(f'{feat}\n{lab}'); x += 1
    x += 0.4
a1.set_xticks(xt); a1.set_xticklabels(xl, fontsize=6); a1.set_ylim(0.5, 1.08)
a1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); a1.set_ylabel('Fits within IoU 0.8 of the annotation')
a1.set_title('Jittered training crops capture signs\nfrom proposal windows', loc='left', fontsize=7)
a1.plot([], [], 'o', mfc='none', mec='k', ms=5, label='crop placed from annotation (diagnostic)')
a1.legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.3)
mm = c.groupby('tau')[['gmac', 'mAP']].mean().sort_index(ascending=False)
a2.scatter(c.gmac, c.mAP, s=6, color='#1f5fa8', alpha=0.35, lw=0, zorder=2)
a2.plot(mm.gmac, mm.mAP, '-o', color='#1f5fa8', ms=4, lw=1.4, zorder=3, label='template detector (threshold sweep)')
for tau, row in mm.iterrows():
    if tau in (0.2, 0.05, 0.005):
        off, ha = ((-4, -11), 'right') if tau == 0.005 else ((5, -10), 'left')
        a2.annotate(f'\u03c4 = {tau:g}', (row.gmac, row.mAP), textcoords='offset points', xytext=off, ha=ha, fontsize=6, color='#1f5fa8')
a2.plot(sel.gmac.mean(), sel.mAP.mean(), 'D', color='#1f5fa8', mec='k', ms=6, zorder=4, label='threshold chosen on held-out images')
a2.scatter([YOLO_GMAC] * len(y), y.mAP.values, s=6, color='#555555', alpha=0.4, lw=0)
a2.errorbar(YOLO_GMAC, y.mAP.mean(), yerr=y.mAP.std(), fmt='s', color='#555555', ms=5, capsize=2, lw=1, label='full-image YOLOv8s')
a2.scatter([N8_GMAC] * len(N8), N8.mAP.values, s=6, color='#7a7a7a', alpha=0.45, lw=0)
a2.errorbar(N8_GMAC, N8.mAP.mean(), yerr=N8.mAP.std(), fmt='^', color='#7a7a7a', ms=5, capsize=2, lw=1, label='full-image YOLOv8n')
a2.set_xlabel('Arithmetic per 960\u00d71280 frame (GMAC)'); a2.set_ylabel('Test mAP@0.5')
a2.set_title('At its held-out threshold, level with YOLOv8n\nand YOLOv8s, with arithmetic between theirs', loc='left', fontsize=7)
a2.set_xlim(10, 58); lo = min(c.mAP.min(), y.mAP.min(), N8.mAP.min()); a2.set_ylim(np.floor((lo - 0.006) * 100) / 100, 0.99)
a2.legend(frameon=False, fontsize=6, loc='lower right')
panel_letter(a1, 'a'); panel_letter(a2, 'b')
fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.2)
fig.savefig(T + 'fig7_application.png', dpi=300)
r_ = fig.canvas.get_renderer()
tx = [(t, t.get_window_extent(r_)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
print('overlaps', [(a.get_text()[:20], b.get_text()[:20]) for i, (a, ba) in enumerate(tx) for b, bb in tx[i + 1:] if ba.overlaps(bb)])
print(mm.round(3).to_string())
