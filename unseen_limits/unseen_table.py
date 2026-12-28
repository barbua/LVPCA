"""Table 3 (unseen speed limits) from eval/*.csv: means and s.d. over the five partitions, per family and over all signs
(families weighted by their number of signs), and paired two-sided t-tests between the variants (novel.py: A all classes,
B held-out classes removed, C digit-blind mask). Writes unseen_summary.csv and unseen_tests.csv to the working directory."""
import os, glob, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(H, "eval", "*.csv")))])
MET = {"S10": ("dist_train", 10, "succ"), "S100": ("dist_train", 100, "succ"), "W100": ("dist_wide", 100, "succ"), "CE": ("dist_train", 100, "center_err"), "IoU": ("dist_train", 100, "iou")}
key = ["feat", "variant", "set", "family", "split"]; P = None
for m, (cond, step, col) in MET.items():
    d = D[(D.cond == cond) & (D.step == step)][key + ["n_signs", col]].rename(columns={col: m})
    a = d.assign(x=d[m] * d.n_signs).groupby(["feat", "variant", "set", "split"])[["x", "n_signs"]].sum(); a[m] = a.x / a.n_signs
    d = pd.concat([d.drop(columns="n_signs"), a[[m]].reset_index().assign(family="all")]); P = d if P is None else P.merge(d, on=key)
G = P.groupby(key[:4])[list(MET)].agg(["mean", "std"]); G.columns = [c if s == "mean" else c + "_sd" for c, s in G.columns]
G.reset_index().to_csv("unseen_summary.csv", index=False)
V = P[P.family == "all"].set_index(["feat", "variant", "set", "split"]); T = []
def test(f, name, x, y):
    for m in MET: d = x[m] - y[m]; T.append(dict(feat=f, test=name, metric=m, diff=d.mean(), n_pos=int((d > 0).sum()), p=stats.ttest_rel(x[m], y[m]).pvalue))
have = set(V.index.droplevel("split"))
for f in sorted(D.feat.unique()):
    for s in ("unseen_test", "unseen_train", "seen_test"):
        for a, b in (("C", "B"), ("B", "A"), ("C", "A")):
            if (f, a, s) in have and (f, b, s) in have: test(f, f"{a}-{b} {s}", V.loc[(f, a, s)], V.loc[(f, b, s)])
pd.DataFrame(T).to_csv("unseen_tests.csv", index=False)
print(G.loc[(slice(None), slice(None), slice(None), "all"), :].round(3).to_string()); print(pd.DataFrame(T).round(4).to_string())
