"""Run all training arms for one seed (sequentially): python run_aam_sweep.py SEED"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_aam
seed = sys.argv[1]
arms = [["--method", "classic"],
        ["--method", "bptt", "--reg", "linear"], ["--method", "bptt", "--reg", "cnn"],
        ["--method", "crbp", "--reg", "cnn"], ["--method", "crbp", "--reg", "linear"],
        ["--method", "rbp", "--reg", "cnn"], ["--method", "rbp", "--reg", "linear"]]
for a in arms:
    t = time.time()
    train_aam.main(a + ["--seed", seed])
    print("ARM DONE", " ".join(a), f"{time.time() - t:.0f}s", flush=True)
