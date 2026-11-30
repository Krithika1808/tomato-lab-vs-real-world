import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300})
R="results/"; BLUE="#2a78d6"; ORG="#eb6834"; GRY="#8a8984"; INK2="#52514e"
# Fig 1 workflow
fig,ax=plt.subplots(figsize=(7.2,2.4)); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,3)
def box(x,y,w,h,t,fc="#f3f6fb",ec=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.1",fc=fc,ec=ec,lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7.6)
def arr(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=INK2,lw=0.9))
box(0.0,1.75,1.9,1.0,"PlantVillage tomato\n18 160 laboratory images\n10 classes")
box(0.0,0.25,1.9,1.0,"PlantDoc tomato\n746 real-world images\n9 classes",fc="#fdf1ea",ec=ORG)
box(2.4,1.0,1.8,1.0,"Resize 256 px,\ncentre-crop 224 px,\nnormalize")
box(4.7,1.0,2.0,1.0,"Frozen ImageNet CNN\n(MobileNetV2, EfficientNet-\nLite4, DenseNet-121,\nResNet-50 v2)")
box(7.2,1.0,1.3,1.0,"Logistic-\nregression\nclassifier")
box(8.85,1.75,1.15,1.0,"Laboratory\ntest (20%)")
box(8.85,0.25,1.15,1.0,"Field test and\nfield-adaptation\n(5-fold)",fc="#fdf1ea",ec=ORG)
arr(1.9,2.25,2.4,1.6); arr(1.9,0.75,2.4,1.4); arr(4.2,1.5,4.7,1.5); arr(6.7,1.5,7.2,1.5); arr(8.5,1.6,8.85,2.2); arr(8.5,1.4,8.85,0.8)
plt.tight_layout(); plt.savefig("figs/fig1_workflow.png",bbox_inches="tight"); plt.close()
# Fig 2 per-class F1 (DenseNet) + adaptation curve
pc=pd.read_csv(R+"per_class.csv"); d=pc[pc.model=="DenseNet-121"].copy()
ad=pd.read_csv(R+"field_adaptation.csv")
fig,axes=plt.subplots(1,2,figsize=(7.4,3.3),gridspec_kw=dict(width_ratios=[1.25,1]))
ax=axes[0]; y=np.arange(len(d)); ax.barh(y-0.19,d.lab_f1,0.36,color=BLUE,label="Laboratory test (PlantVillage)"); 
fv=d.field_f1.where(d.field_n>0); ax.barh(y+0.19,fv.fillna(0),0.36,color=ORG,label="Field test (PlantDoc)")
for i,(n,v) in enumerate(zip(d.field_n,fv)):
    if n==0: ax.text(0.02,i+0.19,"no field images",va="center",fontsize=6.5,color=INK2)
ax.set_yticks(y); ax.set_yticklabels(d.cls,fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0,1.0); ax.set_xlabel("F1-score"); ax.set_title("(A) Per-class F1, DenseNet-121",loc="left",fontsize=9)
ax.legend(fontsize=6.8,frameon=False,loc="lower right",bbox_to_anchor=(1.0,-0.38),ncol=1)
ax=axes[1]; cols={"MobileNetV2":"#2a78d6","EfficientNet-Lite4":"#1baf7a","DenseNet-121":"#eb6834","ResNet-50 v2":"#8a8984"}; xs={"0":0,"10":1,"all":2}
for m,c in cols.items():
    s=ad[(ad.model==m)&(ad["mode"]=="PlantVillage + field")]; x=[xs[str(k)] for k in s.k]
    ax.errorbar(x,s.acc_mean*100,yerr=s.acc_se*100,color=c,marker="o",ms=4,lw=1.2,capsize=2,label=m)
ax.set_xticks([0,1,2]); ax.set_xticklabels(["0","10 per class","All (≈590)"]); ax.set_xlabel("Field images added to training"); ax.set_ylabel("Field accuracy (%)")
ax.set_ylim(15,60); ax.grid(axis="y",color="#e6e5e0",lw=0.6); ax.set_title("(B) Field adaptation",loc="left",fontsize=9); ax.legend(fontsize=6.5,frameon=False,loc="upper left")
plt.tight_layout(); plt.savefig("figs/fig2_perclass_adapt.png",bbox_inches="tight"); plt.close()
# Fig 3 confusion lab vs field (DenseNet)
cf=json.load(open(R+"confusion.json")); C=cf["classes"]; ab=["BS","EB","LB","LM","SLS","TSM","TS","YLCV","MV","H"]
cmap=LinearSegmentedColormap.from_list("b",["#ffffff","#cfe0f6","#6fa3e6","#2a78d6","#123f78"])
fig,axes=plt.subplots(1,2,figsize=(7.4,3.6))
for ax,k,t in zip(axes,["lab","field"],["(A) Laboratory test (n = 3632)","(B) Field test (n = 746)"]):
    m=np.array(cf["conf"]["densenet121"][k],float); rs=m.sum(1,keepdims=True); mn=np.divide(m,rs,out=np.zeros_like(m),where=rs>0)
    ax.imshow(mn,cmap=cmap,vmin=0,vmax=1)
    for i in range(10):
        for j in range(10):
            if rs[i,0]>0 and m[i,j]>0: ax.text(j,i,int(m[i,j]),ha="center",va="center",fontsize=5.6,color="white" if mn[i,j]>0.55 else "#0b0b0b")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xticklabels(ab,fontsize=6.3,rotation=90); ax.set_yticklabels(ab,fontsize=6.3)
    ax.set_xlabel("Predicted",fontsize=8); ax.set_ylabel("Actual",fontsize=8); ax.set_title(t,loc="left",fontsize=8.5)
    for s in ax.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig("figs/fig3_confusion.png",bbox_inches="tight"); plt.close()
print(d[["cls","lab_n","lab_f1","field_n","field_f1","field_recall"]].round(3).to_string())
print(json.dumps(cf["timing"]))
