"""Feature-space fitter arms for one seed: python run_feat_sweep.py SEED"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat_aam
seed = sys.argv[1]
arms = [["--app", "pca", "--method", "bptt"], ["--app", "ae", "--method", "bptt"],
        ["--app", "pca", "--method", "crbp", "--init_from", "bptt", "--lr", "3e-5", "--steps", "1500"],
        ["--app", "ae", "--method", "crbp", "--init_from", "bptt", "--lr", "3e-5", "--steps", "1500"]]
for a in arms:
    t = time.time(); feat_aam.main_train(a + ["--seed", seed]); print("ARM DONE", " ".join(a), f"{time.time() - t:.0f}s", flush=True)
