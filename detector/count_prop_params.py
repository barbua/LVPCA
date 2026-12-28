import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP

import os,sys,json
sys.path.insert(0,os.getcwd()); os.environ["YOLO_OFFLINE"]="1"
import tmpl30_common as C
cwd=os.getcwd(); os.chdir(C.MC); sys.path.insert(0,C.MC)
from pyramid_det import PyramidDet
from pyramid_ats import load_ckpt
run=os.path.abspath(C.prop_run(0)); A=json.load(open(os.path.join(run,"history.json")))["args"]
K=len(json.load(open("mtsd_allsl.json"))["meta"]["classes"])
m=PyramidDet(K,trunk=A["trunk"],sparse_patch=A["sparse_patch"],trunk_weights=A.get("trunk_weights"))
cnt=lambda mod: sum(p.numel() for p in mod.parameters())
d={n:cnt(c) for n,c in m.named_children()}
print(json.dumps(d))
