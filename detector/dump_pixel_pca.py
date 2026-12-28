import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP

import torch, numpy as np
ck=torch.load("tmpl30_pixel/k0/templates.pt",map_location="cpu",weights_only=False)
out={}
for f,d in ck["families"].items():
    out[f+"_mu"]=d["pca"]["mu"].numpy(); out[f+"_Us"]=d["pca"]["Us"].numpy(); out[f+"_ev"]=d["pca"]["ev"].numpy()
    out[f+"_mask"]=np.asarray(d["mask"]); out[f+"_shape"]=np.array(d["pca_shape"])
np.savez("pixel_pca_k0.npz",**out); print({k:v.shape for k,v in out.items()})
