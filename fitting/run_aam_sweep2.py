"""Second sweep for one seed: projected-appearance arms + C-RBP fine-tuned from BPTT.
    python run_aam_sweep2.py SEED"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_aam
seed = sys.argv[1]
P = ["--appearance", "project"]
FT = ["--init_from", "bptt", "--lr", "3e-5", "--steps", "1500"]
arms = [["--method", "classic"] + P,
        ["--method", "bptt", "--reg", "linear"] + P,
        ["--method", "bptt", "--reg", "cnn"] + P,
        ["--method", "crbp", "--reg", "cnn"] + FT,            # predicted appearance, init from BPTT
        ["--method", "crbp", "--reg", "cnn"] + P + FT,        # projected appearance, init from BPTT
        ["--method", "crbp", "--reg", "cnn"] + P,
        ["--method", "rbp", "--reg", "cnn"] + P]
for a in arms:
    t = time.time()
    train_aam.main(a + ["--seed", seed])
    print("ARM DONE", " ".join(a), f"{time.time() - t:.0f}s", flush=True)
