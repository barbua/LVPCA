"""Fig. fig_novel_fits.png: template fits on MTSD-val signs of the six held-out speed limits, partition 0, variant B
(held-out classes removed, full family mask), COCO-pretrained YOLOv8s trunk. Per held-out class its first two test signs;
start = wide perturbation of the annotated box (seed 777), 10 template steps with the template of the sign's family."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os, sys, json, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import novel as NV
from aam_model import perturb_pose, box_iou
k=0; ck=torch.load(os.path.join(HERE,"runs","yolococo_B",f"k{k}","templates.pt"),weights_only=False); fits=NV.load_fits("yolococo",ck)
te=np.load(os.path.join(NV.CROPS,"gt_crops_val.npz"))
names=json.load(open(os.path.join(NV.C.MC,"mtsd_allsl.json")))["meta"]["classes"]
sh=lambda c: (names[c].replace("complementary--maximum-speed-limit-","").replace("--g1","")+" plate") if names[c].startswith("complementary") else names[c].replace("regulatory--maximum-speed-limit-","").replace("--g"," g")
pick=[i for c in [4,8,16,21,11,20] for i in np.nonzero(te["cls"]==c)[0][:2]]
F=NV.inputs("yolococo",k,ck,te["images"][pick]); P=NV.to_pose(te["box"][pick]).to(NV.dev)
g=torch.Generator(device=NV.dev).manual_seed(777); p0=perturb_pose(P,g,0.5,0.4,0.15); out=[]
with torch.no_grad():
    for j in range(len(pick)):
        fit=fits[int(te["fam"][pick[j]])]; p=p0[j:j+1]
        for t in range(10): p,_=fit.step(F[j:j+1],p)
        out.append(p[0])
p10=torch.stack(out); iou0=box_iou(p0,P).cpu().numpy(); iou10=box_iou(p10,P).cpu().numpy()
def rect(ax,pose,**kw):
    cx,cy,lw,lh=[float(x) for x in pose]; w,h=np.exp(lw),np.exp(lh); ax.add_patch(Rectangle((cx-w/2,cy-h/2),w,h,fill=False,**kw))
plt.rcParams.update({"font.size":7})
fig,axs=plt.subplots(2,6,figsize=(7.2,3.0))
for j,ax in enumerate(axs.T.ravel()):
    i=pick[j]; ax.imshow(te["images"][i]); ax.set_axis_off()
    rect(ax,P[j].cpu(),ec="#f2c200",lw=1.0); rect(ax,p0[j].cpu(),ec="white",lw=0.9,ls="--"); rect(ax,p10[j].cpu(),ec="#1f5fa8",lw=1.2)
    ax.set_title(f"{sh(int(te['cls'][i]))}  IoU {iou0[j]:.2f}\u2192{iou10[j]:.2f}",fontsize=6.5,loc="left")
fig.subplots_adjust(left=0.01,right=0.99,top=0.92,bottom=0.01,wspace=0.06,hspace=0.18)
fig.savefig(os.path.join(HERE,"fig_novel_fits.png"),dpi=300)
print("IoU start",np.round(iou0,2).tolist()); print("IoU fit",np.round(iou10,2).tolist())
