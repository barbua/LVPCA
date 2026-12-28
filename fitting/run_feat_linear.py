"""Linear-regressor arms on DINOv3 features + PCA for one seed: python run_feat_linear.py SEED
(classic ridge AAM -> BPTT from the ridge solution -> C-RBP fine-tuned from BPTT)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat_aam
seed = sys.argv[1]
arms = [["--method", "classic"],
        ["--method", "bptt", "--reg", "linear", "--init_from", "classic", "--lr", "1e-6"],
        ["--method", "crbp", "--reg", "linear", "--init_from", "bptt", "--lr", "3e-7", "--steps", "1500"]]
skip_classic = os.path.exists(os.path.join(feat_aam.RUNS, f"classic_linear_pca_s{seed}.pt"))
for a in arms[1 if skip_classic else 0:]:
    t = time.time(); feat_aam.main_train(["--app", "pca"] + a + ["--seed", seed])
    print("ARM DONE", " ".join(a), f"{time.time() - t:.0f}s", flush=True)
