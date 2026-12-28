"""Projected-appearance CNN arms (lr 1e-4, grad clip 1.0) + predicted-appearance BPTT control with the
same optimizer settings, for one seed: python run_aam_sweep3.py SEED"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_aam
seed = sys.argv[1]
P = ["--appearance", "project"]
OPT = ["--lr", "1e-4", "--clip", "1.0"]
FT = ["--init_from", "bptt", "--lr", "3e-5", "--clip", "1.0", "--steps", "1500"]
arms = [["--method", "bptt", "--reg", "cnn"] + P + OPT,
        ["--method", "crbp", "--reg", "cnn"] + P + FT,
        ["--method", "bptt", "--reg", "cnn"] + OPT + ["--tag", "_lr1e-4"],     # control: predicted appearance, same optimizer
        ["--method", "crbp", "--reg", "cnn"] + P + OPT,
        ["--method", "rbp", "--reg", "cnn"] + P + OPT]
for a in arms:
    t = time.time()
    train_aam.main(a + ["--seed", seed])
    print("ARM DONE", " ".join(a), f"{time.time() - t:.0f}s", flush=True)
