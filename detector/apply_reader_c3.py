"""Apply a saved reader (trained on the 20-iteration refinements of the training images) to the 3-iteration refinements.
Usage: python apply_reader_c3.py SPLIT TAG   TAG: y | yd (TMPL30_FEAT=yolo), 2 (TMPL30_FEAT=dinov3)"""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, numpy as np, torch
import tmpl30_common as C, tmpl30_reader2 as R
HERE = os.path.dirname(os.path.abspath(__file__)); k, tag = int(sys.argv[1]), sys.argv[2]; KD = os.path.join(HERE, C.ROOT, f"k{k}")
m = (R.Reader3(k) if tag == "y" else R.Reader2()).to("cuda")
m.load_state_dict(torch.load(os.path.join(KD, f"greedy_reader{tag}.pt"), weights_only=False)["state_dict"]); m.eval()
for s in ("heldout", "test"):
    x = torch.from_numpy(np.load(os.path.join(KD, f"greedy_{s}_all_rgb.npz"))["d0_rgb"]).to("cuda").permute(0, 3, 1, 2)
    with torch.no_grad(): lp = torch.cat([torch.log_softmax(m(x[j:j + 256].float() / 255), 1) for j in range(0, len(x), 256)]).cpu().numpy()
    np.savez(os.path.join(KD, f"greedy_{s}_all_lp{tag}.npz"), d0_lp=lp)
print("applied", tag, k)
