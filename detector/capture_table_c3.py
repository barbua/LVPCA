"""Table tab:capture and Figure 7a: template capture from proposal windows, partition 0, test set (366 signs).
Start = the window among the 300 highest-pi candidates with the highest IoU with the sign; 3 steps of each family template;
box from the family with the lowest residual energy (iou_best, best_family). Inputs (TMPL30_VER=_p3 runs of
tmpl30_capture2.py / tmpl30_capture.py): tmpl30_p3, tmpl30_jit_p3, tmpl30_yolo_p3 /k0/capture*.csv.
Writes p3_tables/capture_ranked_sp0.csv and prints the LaTeX rows."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import pandas as pd
def summ(d, col='iou_best'):
    return dict(n=len(d), ge05=(d[col] >= 0.5).mean(), ge08=(d[col] >= 0.8).mean(), family_ok=(d.best_family == d.family).mean(),
                median_start_iou=d.iou_anchor.median())
rows = []
for feat, root in [('DINOv3', RP.DETECTOR + '/tmpl30_c3'), ('YOLOv8s', RP.DETECTOR + '/tmpl30_yolo_c3')]:
    c2 = pd.read_csv(f'{root}/k0/capture2_all_templates_anchor.csv')
    gt = pd.read_csv(f'{root}/k0/capture_all_templates_anchor_gtcrop.csv')
    jit = pd.read_csv((RP.DETECTOR + '/tmpl30_jit_c3' if feat == 'DINOv3' else root) + '/k0/capture2_all_templates_jit.csv')
    rows += [dict(templates=f'{feat}, centered', crop='window', **summ(c2[c2.recrop == 0])),
             dict(templates=f'{feat}, centered', crop='window, 2 re-crops', **summ(c2[c2.recrop == 2])),
             dict(templates=f'{feat}, centered', crop='annotation', **summ(gt, 'iou_best_3')),
             dict(templates=f'{feat}, jittered', crop='window', **summ(jit[jit.recrop == 0]))]
C = pd.DataFrame(rows); C.to_csv('p3_tables/capture_ranked_sp0.csv', index=False)
for r in C.itertuples(): print(f'{r.templates} & {r.crop} & {r.ge05:.3f} & {r.ge08:.3f} & {r.family_ok:.3f} \\\\')
