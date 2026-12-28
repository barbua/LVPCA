"""Table tab:families (three sign families): one template per family, five detection partitions.
Inputs: fam_eval/sp{k}_{pix,dcl,dcnn}.csv and fam_eval/sp{k}_ycnn_p2.csv (YOLOv8s features of the retrained proposal trunk).
Bold = best mean within a family; dagger = not significantly worse than the best (one-sided paired t-test, p >= 0.05;
center error compared on log scale). Writes p2_tables/families_summary.csv and prints the LaTeX table body."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import numpy as np, pandas as pd
from scipy import stats
CFG = {'pix': 'Pixels, CNN, BPTT', 'dcl': 'DINOv3, linear, classic AAM', 'dcnn': 'DINOv3, CNN, BPTT', 'ycnn': 'YOLOv8s, CNN, BPTT'}
FILE = {'pix': 'pix', 'dcl': 'dcl', 'dcnn': 'dcnn', 'ycnn': 'ycnn_c'}
FAMS = ['round', 'white', 'yellow']
TITLE = {'round': 'Round signs (14 classes; 264 test signs)', 'white': 'White rectangular signs (6 classes; 37 test signs)',
         'yellow': 'Yellow complementary plates (10 classes; 65 test signs)'}
# key: (set, cond, step, column, higher is better)
MET = {'S10': ('test', 'dist_train', 10, 'succ', True), 'S100': ('test', 'dist_train', 100, 'succ', True),
       'W100': ('test', 'dist_wide', 100, 'succ', True), 'CE': ('test', 'dist_train', 100, 'center_err', False),
       'IoU': ('test', 'dist_train', 100, 'iou', True), 'H10': ('heldout', 'dist_train', 10, 'succ', True)}
D = pd.concat([pd.read_csv(RP.DETECTOR + f'/fam_eval/sp{k}_{FILE[c]}.csv').assign(config=c) for k in range(5) for c in CFG])
def vals(f, c, key):
    s, cond, step, col, _ = MET[key]
    d = D[(D.config == c) & (D.family == f) & (D.set == s) & (D.cond == cond) & (D.step == step)]
    return d.groupby('split')[col].last().sort_index()
rows, mark = [], {}
for f in FAMS:
    for key, (_, _, _, _, hib) in MET.items():
        V = {c: vals(f, c, key) for c in CFG}
        best = (max if hib else min)(CFG, key=lambda c: V[c].mean())
        for c in CFG:
            if c == best: mark[(f, c, key)] = 'best'; continue
            a, b = V[c], V[best]
            if key == 'CE': a, b = np.log(a), np.log(b)
            d = (a - b).values if hib else (b - a).values
            mark[(f, c, key)] = 'dag' if stats.ttest_1samp(d, 0.0, alternative='less').pvalue >= 0.05 else ''
    for c in CFG:
        r = dict(family=f, config=c)
        for key in MET:
            v = vals(f, c, key); r[key + '_mean'] = v.mean(); r[key + '_sd'] = v.std(ddof=1); r[key + '_mark'] = mark[(f, c, key)]
        rows.append(r)
A = pd.DataFrame(rows); A.to_csv('p2_tables/families_summary.csv', index=False)
Ai = A.set_index(['family', 'config'])
def cell(f, c, key):
    m, s = Ai.loc[(f, c), [key + '_mean', key + '_sd']]; t = f'{m:.3f} $\\pm$ {s:.3f}'; mk = mark[(f, c, key)]
    return '\\textbf{' + t + '}' if mk == 'best' else (t + '$^{\\dagger}$' if mk == 'dag' else t)
L = []
for f in FAMS:
    if f != 'round': L.append('\\midrule')
    L.append(f'\\multicolumn{{7}}{{l}}{{\\textit{{{TITLE[f]}}}}} \\\\')
    for c in CFG: L.append(CFG[c] + ' & ' + ' & '.join(cell(f, c, k) for k in MET) + ' \\\\')
body = '\n'.join(L); open('p2_tables/families_table_body.tex', 'w', encoding='utf-8').write(body + '\n'); print(body)
