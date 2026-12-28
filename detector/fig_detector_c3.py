"""Figure 3 (fig_detector.pdf): schematic of the template detector, illustrated with the first Figure 8 example
(partition 0 test image; heads-retrained proposal network, YOLOv8s templates, COCO YOLOv8s reader)."""
import os as _os, sys as _sys; _sys.path.insert(1, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import repo_paths as RP
import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image


import sys
os.environ.setdefault('TMPL30_VER', '_c3'); os.environ.setdefault('PROP_RUNS', 'props_runs_coco')
sys.path.insert(0, os.getcwd())
import tmpl30_common as TC

# Load proposal data
P = np.load('props_c/sp0_test_all.npz')
z = np.load('tmpl30_yolo_c3/k0/greedy_test_all.npz')
lp = np.load('tmpl30_yolo_c3/k0/greedy_test_all_lpycf2.npz')

TV = json.load(open(os.path.join(TC.MC, 'det_targets_allsl.json')))['val']
HW = TC.image_sizes()
names = json.load(open(os.path.join(TC.MC, 'mtsd_allsl.json')))['meta']['classes']
FAMILY = TC.FAMILY

def iou(a, b):
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    I = max(0, y1 - y0) * max(0, x1 - x0)
    ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return I / (ar(a) + ar(b) - I)

d = 0
img = z[f'd{d}_img']
keys = z['keys']
fam = z[f'd{d}_fam']
fb = z[f'd{d}_fit_box']
anc = z[f'd{d}_anchor']
L = lp[f'd{d}_lp']

rows = []
for n in range(len(img)):
    k = str(keys[img[n]])
    g = np.array(TV[k]['gt'], float).reshape(-1, 5)
    if not len(g):
        continue
    box = fb[n, fam[n]]
    ious = [iou(box, gg[:4]) for gg in g]
    j = int(np.argmax(ious))
    rows.append(dict(n=n, key=k, gcls=int(g[j, 4]), gfam=int(FAMILY[int(g[j, 4])]),
                     fam=int(fam[n]), iou_fit=ious[j], iou_anc=iou(anc[n], g[j, :4]),
                     pred=int(L[n].argmax()), prob=float(np.exp(L[n].max())), gbox=g[j, :4]))

R = pd.DataFrame(rows)
R['gain'] = R.iou_fit - R.iou_anc
ok = R[(R.iou_fit >= 0.8) & (R.pred == R.gcls) & (R.fam == R.gfam)]

pick = []
for f in range(3):
    sub = ok[ok.gfam == f].copy()
    med = sub.gain.median()
    sub['dm'] = (sub.gain - med).abs()
    sub = sub.sort_values('dm').drop_duplicates('key')
    pick += list(sub.head(2).itertuples())

p0 = pick[0]
key = p0.key
hw = HW[key]
Aimg = np.asarray(TC.load_image(key))
sc = 1280 / hw[1]
Alb = np.asarray(Image.fromarray(Aimg).resize((1280, int(round(hw[0] * sc))), Image.BILINEAR))

win = anc[p0.n]
fit = fb[p0.n, fam[p0.n]]
gbox = p0.gbox

cand = P['d0_anchor'][np.nonzero(P['d0_img'] == list(P['keys']).index(p0.key))[0]]
cpi = P['d0_pi'][np.nonzero(P['d0_img'] == list(P['keys']).index(p0.key))[0]]
order = np.argsort(-cpi)
cand = cand[order]
# boxes are in letterbox coordinates; map them to the 1280-wide resized original image
to_alb = lambda b: np.asarray(TC.lb_to_orig(np.asarray(b, float), hw), float) * sc
win, fit, gbox = to_alb(win), to_alb(fit), to_alb(gbox)
cand = np.stack([to_alb(b) for b in cand])

Z = 110
cy, cx = (win[0] + win[2]) / 2, (win[1] + win[3]) / 2
zx0, zy0 = int(max(0, cx - Z)), int(max(0, cy - Z))
zimg = Alb[zy0:zy0 + 2 * Z, zx0:zx0 + 2 * Z]

side = (np.sqrt((win[2] - win[0]) * (win[3] - win[1]))) * 160 / 49.5
y0c, x0c = int(cy - side / 2), int(cx - side / 2)
crop = np.asarray(Image.fromarray(Alb[max(0, y0c):y0c + int(side), max(0, x0c):x0c + int(side)]).resize((160, 160), Image.BICUBIC))
k = 160 / side

pad = 1.25
fh, fw = fit[2] - fit[0], fit[3] - fit[1]
fcy, fcx = (fit[0] + fit[2]) / 2, (fit[1] + fit[3]) / 2
ap = Alb[int(fcy - pad * fh / 2):int(fcy + pad * fh / 2), int(fcx - pad * fw / 2):int(fcx + pad * fw / 2)]
ap = np.asarray(Image.fromarray(ap).resize((64, 64), Image.BICUBIC))

BLUE = '#1f5fa8'
LB = '#dce8f5'
GR = '#eeeeee'
OR = '#e08a2c'
LO = '#fbe5cf'
DK = '#333333'
FT, FS = 7.6, 6.6
H = 60

cells = [('box', 8), ('family\nclass', 1), ('score', 2), ('20 appearance coefficients', 40)]
cells2 = [('20 appearance coefficients', 40), ('box', 8), ('family\nclass', 1), ('score', 2)]


def apply_figure_style(sizes=(8, 7, 6)):
    mpl.rcParams.update({'font.size': sizes[2], 'axes.titlesize': sizes[1], 'axes.labelsize': sizes[1],
                         'xtick.labelsize': sizes[2], 'ytick.labelsize': sizes[2], 'legend.fontsize': sizes[2]})
print('example', key, 'IoU window', round(p0.iou_anc, 2), 'fit', round(p0.iou_fit, 2), 'read', names[p0.pred], round(p0.prob, 2))
plt.close('all')
apply_figure_style(sizes=(FT,FS,FS))
fig=plt.figure(figsize=(7.2,6.0)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,72); ax.set_ylim(0,H); ax.axis('off')
def thumb(img,x,y,w,h):
    a=fig.add_axes([x/72,y/H,w/72,h/H]); a.imshow(img); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_linewidth(0.5); s.set_color('#888888')
    return a
def box(x,y,w,h,title,sub=None,fc=GR,ec='#888888',tc='k',sx=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=0.8',fc=fc,ec=ec,lw=0.8))
    cx_=x+w/2 if sx is None else sx
    ax.text(cx_,y+h-1.0,title,ha='center',va='top',fontsize=FT,weight='bold',color=tc)
    if sub: ax.text(cx_,y+0.8,sub,ha='center',va='bottom',fontsize=FS,color=tc,linespacing=1.2)
def arr(pts,col=DK):
    xs,ys=zip(*pts)
    if len(pts)>2: ax.plot(xs[:-1],ys[:-1],color=col,lw=0.9,solid_capstyle='butt')
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=8,lw=0.9,color=col,shrinkA=0,shrinkB=0))
ax.add_patch(FancyBboxPatch((1.0,10.2),70.0,48.8,boxstyle='round,pad=0,rounding_size=1.5',fc='none',ec='#777777',lw=0.9,ls=(0,(4,3))))
ax.text(2.2,57.6,'On the sensor',fontsize=FT,style='italic',color='#555555',va='center')
ax.text(69.8,57.6,'per 960×1280 frame: 20.7 GMAC + 1.14 GMAC per refinement',fontsize=FS,color='#555555',ha='right',va='center')
ax.text(2.2,55.0,'Proposals (once per frame)',fontsize=FT,weight='bold',color=DK,va='center')
a=thumb(Alb,2.6,43.4,14.0,10.5); a.add_patch(Rectangle((cx-Z,cy-Z),2*Z,2*Z,fill=False,ec='white',lw=0.7))
ax.text(9.6,42.6,'frame, 960×1280',fontsize=FS,ha='center',va='top')
arr([(17.1,48.6),(19.6,48.6)])
box(20.0,43.6,13.0,10.2,'COCO trunk (frozen)','YOLOv8s layers 0–4\nat scales 1, 0.71, 0.5\n128 channels, stride 8\n18.3 GMAC')
arr([(33.6,48.6),(36.0,48.6)])
box(36.4,43.6,13.0,10.2,'Proposal heads','objectness $o_{ij}$\nwindow size $q(k\\,|\\,i,j)$\n120×160 cells × 5 sizes\n2.4 GMAC')
arr([(50.0,48.6),(52.4,48.6)])
box(52.8,43.6,17.6,10.2,'Rank by $\\pi=p\\,q$',fc=GR)
a=thumb(zimg,54.4,44.2,7.0,7.0)
for b in cand[:12][::-1]: a.add_patch(Rectangle((b[1]-zx0,b[0]-zy0),b[3]-b[1],b[2]-b[0],fill=False,ec='white',lw=0.4,alpha=0.85))
a.set_xlim(0,2*Z); a.set_ylim(2*Z,0)
ax.text(62.2,50.6,'keep the 300\nhighest $\\pi$\nof 96,000\nwindows',fontsize=FS,va='top',linespacing=1.2)
arr([(61.6,43.3),(61.6,40.8),(8.0,40.8),(8.0,37.6)])
ax.text(10.0,39.2,'Greedy refinement (per candidate)',fontsize=FT,weight='bold',color=BLUE,va='center')
box(1.8,27.8,12.6,9.6,'Next candidate','highest $\\pi$ not\nsuppressed; stop if\n$s=\\sigma(o_{ij})\\,q<\\tau_s$',fc=LB,ec=BLUE)
arr([(14.8,32.6),(17.0,32.6)])
a=thumb(crop,17.4,28.6,8.4,8.4); a.add_patch(Rectangle(((win[1]-x0c)*k,(win[0]-y0c)*k),(win[3]-win[1])*k,(win[2]-win[0])*k,fill=False,ec='white',ls='--',lw=0.7))
ax.text(21.6,27.8,'crop 160×160\naround window',fontsize=FS,ha='center',va='top',linespacing=1.15)
arr([(26.4,32.6),(28.4,32.6)])
box(28.8,27.8,12.4,9.6,'Early features','same trunk, 2× crop\nchannel PCA 128→32\n0.76 GMAC',fc=LB,ec=BLUE)
arr([(41.6,32.6),(43.4,32.6)])
box(43.8,27.8,13.4,9.6,'Family templates','round, white, yellow\n3 iterations each\nlowest energy wins\n0.20 GMAC',fc=LB,ec=BLUE)
arr([(57.6,32.6),(59.4,32.6)])
a=thumb(crop,59.8,28.6,8.4,8.4)
a.add_patch(Rectangle(((win[1]-x0c)*k,(win[0]-y0c)*k),(win[3]-win[1])*k,(win[2]-win[0])*k,fill=False,ec='white',ls='--',lw=0.6))
a.add_patch(Rectangle(((fit[1]-x0c)*k,(fit[0]-y0c)*k),(fit[3]-fit[1])*k,(fit[2]-fit[0])*k,fill=False,ec=BLUE,lw=1.2))
ax.text(64.0,27.8,f'fitted box\nIoU {p0.iou_anc:.2f} → {p0.iou_fit:.2f}',fontsize=FS,ha='center',va='top',linespacing=1.15,color=BLUE)
arr([(61.0,24.8),(61.0,23.6),(8.0,23.6),(8.0,27.4)],col=BLUE)
ax.text(34.5,22.9,'suppress candidates centered inside the fitted box or with IoU ≥ 0.3, then take the next',fontsize=FS,ha='center',va='top',color=BLUE)
arr([(67.0,24.8),(67.0,19.4)],col=OR)
ax.text(2.2,20.8,'Reading and coding (per refined candidate)',fontsize=FT,weight='bold',color=OR,va='center')
box(49.6,11.2,20.8,7.8,'Reader',None,fc=LO,ec=OR,sx=64.4)
a=thumb(ap,50.6,11.8,5.4,6.6)
ax.text(56.8,11.9,'YOLOv8s layers 0–4, 2 tuned\non 64×64 aligned patch\n30 classes + background\n0.17 GMAC',fontsize=FS,va='bottom',linespacing=1.2)
arr([(49.2,15.1),(46.8,15.1)],col=OR)
box(21.8,11.2,24.6,7.8,'Fused score',None,fc=LO,ec=OR)
ax.text(34.1,11.9,'logistic model on reader log posterior,\nproposal terms ($o_{ij}$, $\\log q$, $\\log\\pi$)\nand fit quality (energy, drift, box change)',fontsize=FS,ha='center',va='bottom',linespacing=1.2)
box(2.0,11.2,17.6,7.8,'Appearance code',None,fc=LO,ec=OR)
ax.text(10.8,11.9,'RGB PCA of the 40×40\npatch in the fitted box\n20 coefficients, 0.1 MMAC',fontsize=FS,ha='center',va='bottom',linespacing=1.2)
arr([(44.0,10.8),(44.0,7.6)],col=DK); arr([(10.8,10.8),(10.8,7.6)],col=DK)
ax.text(27.4,9.1,'transmitted: 51 bytes per detected sign',fontsize=FS,ha='center',va='center',color=DK)
cells2=[('20 appearance coefficients',40),('box',8),('family\nclass',1),('score',2)]
x=3.0; scale=47.4/51
for name,b in cells2:
    w=max(b*scale,4.6) if b<8 else b*scale
    ax.add_patch(Rectangle((x,1.6),w,5.4,fc='white' if b!=40 else LB,ec=DK,lw=0.8))
    ax.text(x+w/2,4.3,f"{name}\n{b} B",ha='center',va='center',fontsize=FS,linespacing=1.1); x+=w
ax.text(x+1.0,4.3,'record',fontsize=FT,weight='bold',ha='left',va='center')
fig.savefig(os.path.join('paper_results_c3', 'fig_detector.pdf')); fig.savefig(os.path.join('paper_results_c3', 'fig_detector.png'),dpi=250)
