"""Recompute the paper's result tables from the per-partition result files stored in this repository (CPU, about a minute; no data set,
GPU or trained weights needed). Writes to tables/: one .txt log per script, with the LaTeX rows, and the CSV files.
Usage: python make_tables.py"""
import os, sys, shutil, subprocess
R = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(R, "tables"); D = os.path.join(R, "detector")
for d in ("", "p2_tables", "p3_tables"): os.makedirs(os.path.join(T, d), exist_ok=True)
JOBS = [("sign40_tables_c.py", "Tables 1 and 8, speed limit 40"), ("families_table_c.py", "Table 2, three sign families"), ("paper_numbers_c3.py", "Tables 4, 6, 10 and detection times"),
        ("image_error_table.py", "Table 4, image error; crops from the 960x1280 frame"), ("capture_table_c3.py", "Table 9, template capture"), ("iters_table_c3.py", "Table 11, fitting iterations"),
        ("fig7_application_c3.py", "Figure 6")]
bad = []
for s, what in JOBS:
    cwd = D if s.startswith("iters_table") else T
    e = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg"); e.pop("PYTHONSAFEPATH", None)
    r = subprocess.run([sys.executable, os.path.join(D, s)], cwd=cwd, env=e, capture_output=True, text=True, encoding="utf-8")
    with open(os.path.join(T, s[:-3] + ".txt"), "w", encoding="utf-8") as f: f.write(r.stdout + r.stderr)
    print(("ok      " if r.returncode == 0 else "FAILED  ") + f"{what}: tables/{s[:-3]}.txt", flush=True); bad += [s] * (r.returncode != 0)
for f in ("iters_per_partition.csv", "iters_summary_vs3.csv", "iters_table_body_vs3.tex"):
    if os.path.exists(os.path.join(D, f)): shutil.move(os.path.join(D, f), os.path.join(T, f))
sys.exit(bool(bad))
