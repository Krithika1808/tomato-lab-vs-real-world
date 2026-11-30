import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
INK, INK2 = "#1f1f1d", "#52514e"
LAB, LABF = "#2a78d6", "#eaf2fc"; FLD, FLDF = "#d9622b", "#fdf0e8"; NEU, NEUF = "#5b5a56", "#f4f3f0"; GRN, GRNF = "#1a8f63", "#e8f6f0"
fig, ax = plt.subplots(figsize=(14.5, 8.0)); ax.set_xlim(-1, 141); ax.set_ylim(-1, 78); ax.axis("off")
def rbox(x, y, w, h, ec, fc, lw=1.3, r=1.3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw, ls=ls))
def tb(xc, ytop, title, lines, ts=7.8, ls=6.7, gap=2.25):
    y = ytop
    if title: ax.text(xc, y, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=INK); y -= 2.9
    for l in lines: ax.text(xc, y, l, ha="center", va="center", fontsize=ls, color=INK2); y -= gap
def card(x, y, w, h, ec, fc, title, lines, **k):
    rbox(x, y, w, h, ec, fc); tb(x + w / 2, y + h - 2.3, title, lines, **k)
def arr(x1, y1, x2, y2, c=INK2, lw=1.25, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, mutation_scale=10, shrinkA=0, shrinkB=0))
def line(xs, ys, c=INK2, lw=1.25, ls="-"): ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle="round")
# stage frames (y 15-66)
S = [(0, 23, "Image data"), (25, 15, "Preparation"), (42, 22, "Feature extraction"), (66, 23, "Data partitioning"), (91, 21, "Classifier training"), (115, 25, "Evaluation")]
for i, (x, w, lab) in enumerate(S):
    rbox(x, 15, w, 52, "#d9d8d3", "#fbfbfa", lw=0.8, r=1.6, ls=(0, (3, 2)))
    ax.add_patch(plt.Circle((x + 2.6, 70.5), 1.65, color=INK)); ax.text(x + 2.6, 70.5, str(i + 1), ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
    ax.text(x + 4.9, 70.5, lab, ha="left", va="center", fontsize=8.8, fontweight="bold", color=INK)
# 1 data
card(1.2, 43, 20.6, 22, LAB, LABF, "PlantVillage (laboratory)", ["18 160 tomato leaf images", "10 classes: 8 diseases,", "spider-mite damage, healthy", "Single leaf, uniform", "background, controlled light", "CC BY-SA 3.0"])
card(1.2, 17, 20.6, 22, FLD, FLDF, "PlantDoc (real-world)", ["746 tomato leaf images", "9 of 10 classes", "(no target spot)", "Natural background, light", "and pose (web photographs)", "CC BY 4.0"])
# 2 preprocessing (all images)
card(26.2, 27, 12.6, 28, NEU, NEUF, "All images", ["", "Resize shorter", "side to 256 px", "", "Centre-crop", "224 × 224 px", "", "Normalize per", "network"], ts=7.8, gap=2.15)
arr(21.8, 54, 26.2, 45, LAB); arr(21.8, 28, 26.2, 37, FLD)
# 3 features
rbox(43.2, 17, 19.6, 48, NEU, "#ffffff")
tb(53, 62.6, "Frozen ImageNet CNN", ["weights not retrained;", "global-pool output =", "feature vector"], ts=7.8, ls=6.5, gap=2.1)
for i, (n, f) in enumerate([("MobileNetV2", "1280 features"), ("EfficientNet-Lite4", "1280 features"), ("DenseNet-121", "1024 features"), ("ResNet-50 v2", "2048 features")]):
    y = 48 - i * 7.4
    rbox(44.6, y, 16.8, 6.1, NEU, NEUF, lw=1.0, r=0.9)
    ax.text(53, y + 4.0, n, ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK); ax.text(53, y + 1.8, f, ha="center", va="center", fontsize=6.3, color=INK2)
ax.text(53, 19.3, "one network at a time", ha="center", fontsize=6.3, style="italic", color=INK2)
arr(38.8, 41, 43.2, 41)
# 4 partitioning
YA, YB, YC, YD = 56.5, 45, 31.5, 17.5   # bottoms of boxes A-D (height 9 / 9 / 10 / 11)
card(67.2, YA, 20.6, 9, LAB, LABF, "Training split (80%)", ["14 528 PlantVillage images", "5 stratified splits, seeds 42-46"], ls=6.3)
card(67.2, YB, 20.6, 9, LAB, LABF, "Test split (20%)", ["3 632 PlantVillage images", "per split"], ls=6.3)
card(67.2, YC, 20.6, 10, FLD, FLDF, "Real-world test set", ["all 746 PlantDoc images", "never used for training"], ls=6.3)
card(67.2, YD, 20.6, 11, FLD, FLDF, "Adaptation folds", ["744 PlantDoc images, 8 classes", "5 stratified folds:", "4 training + 1 held-out"], ls=6.3)
# feature container -> partitions (bus)
line([62.8, 64.6], [41, 41]); line([64.6, 64.6], [YD + 5.5, YA + 4.5])
for y, c in [(YA + 4.5, LAB), (YB + 4.5, LAB), (YC + 5, FLD), (YD + 5.5, FLD)]: arr(64.6, y, 67.2, y, c)
# 5 classifiers
card(92.2, 53.5, 18.6, 12, GRN, GRNF, "Laboratory classifier", ["logistic regression on", "training-split features", "C by 3-fold CV (0.01-1)", "balanced class weights"], ls=6.3, gap=2.05)
card(92.2, 17.5, 18.6, 15, GRN, GRNF, "Adaptation classifier", ["logistic regression on", "4000 PlantVillage images", "+ 0, 10 or all field images", "per class from the 4", "training folds (weight ×10)"], ls=6.3, gap=2.05)
arr(87.8, YA + 4.5, 92.2, YA + 4.5, LAB)
arr(87.8, YD + 5.5, 92.2, YD + 5.5, FLD)
ax.text(89.9, YD + 6.2, "training\nfolds", ha="center", va="bottom", fontsize=5.4, color=FLD, linespacing=0.9)
# 6 evaluation
card(116.2, 44, 22.6, 11, LAB, LABF, "Laboratory test", ["accuracy, macro-F1", "mean ± SE over 5 splits"], ls=6.4)
card(116.2, 30.5, 22.6, 11, FLD, FLDF, "Real-world test", ["no retraining; accuracy,", "macro-F1, top-3, bootstrap 95% CI"], ls=6.3)
card(116.2, 17.5, 22.6, 11, GRN, GRNF, "Adaptation test", ["held-out field fold;", "mean ± SE over 5 folds"], ls=6.4)
# data arrows into evaluation (through free corridor of classifier column)
arr(87.8, YB + 3, 116.2, YB + 3, LAB); ax.text(102, YB + 3.8, "test images", ha="center", fontsize=5.8, color=LAB)
arr(87.8, YC + 3, 116.2, YC + 3, FLD); ax.text(102, YC + 3.8, "real-world images", ha="center", fontsize=5.8, color=FLD)
arr(110.8, YD + 5.5, 116.2, YD + 5.5, GRN); ax.text(113.5, YD + 6.6, "", fontsize=5)
line([77.5, 77.5], [YD, 16.0], FLD, lw=1.0, ls=(0, (3, 2))); line([77.5, 127.5], [16.0, 16.0], FLD, lw=1.0, ls=(0, (3, 2)))
ax.annotate("", xy=(127.5, 17.5), xytext=(127.5, 16.0), arrowprops=dict(arrowstyle="-|>", color=FLD, lw=1.0, mutation_scale=9, shrinkA=0, shrinkB=0))
ax.text(102, 15.6, "held-out fold (test)", ha="center", va="top", fontsize=5.8, color=FLD)
# trained-model bus from laboratory classifier to lab and real-world tests
line([110.8, 113.6], [59.5, 59.5], GRN); line([113.6, 113.6], [59.5, 35.5], GRN)
arr(113.6, 51.5, 116.2, 51.5, GRN); arr(113.6, 37.5, 116.2, 37.5, GRN)
ax.text(112.6, 44.5, "trained model", ha="center", va="center", rotation=90, fontsize=5.8, color=GRN)
# bias-check strip
rbox(0, 1, 140, 11.5, NEU, "#fbfbfa", lw=0.9, r=1.6, ls=(0, (3, 2)))
ax.text(1.5, 10.6, "Control analysis: background-bias check", ha="left", va="center", fontsize=8.2, fontweight="bold", color=INK)
steps = [("PlantVillage raw images", "18 160, no CNN"), ("8 background pixels per image", "4 corners + 4 edge mid-points (24 values)"), ("Random forest", "300 trees"), ("Same 5 stratified 80:20 splits", "seeds 42-46"), ("Accuracy vs majority-class rate", "measures acquisition bias")]
xs = [2, 30, 63, 86, 112]; ws = [24, 29, 19, 22, 26]
for (t, s), x, w in zip(steps, xs, ws):
    rbox(x, 2.2, w, 6.3, NEU, NEUF, lw=1.0, r=0.9); ax.text(x + w / 2, 6.3, t, ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK); ax.text(x + w / 2, 4.0, s, ha="center", va="center", fontsize=6.0, color=INK2)
for i in range(4): arr(xs[i] + ws[i], 5.35, xs[i + 1], 5.35)
line([1.2 + 0.0, -0.4], [54, 54], LAB, ls=(0, (3, 2))); line([-0.4, -0.4], [54, 8.6], LAB, ls=(0, (3, 2))); arr(-0.4, 8.6, 2, 7.0, LAB, ls="--")
# legend
lx = 6
for c, f, t in [(LAB, LABF, "Laboratory data and test"), (FLD, FLDF, "Real-world data and test"), (GRN, GRNF, "Trained classifiers and adaptation"), (NEU, NEUF, "Shared processing and control analysis")]:
    rbox(lx, 74.6, 2.3, 1.7, c, f, lw=1.0, r=0.4); ax.text(lx + 3.1, 75.45, t, va="center", fontsize=7.0, color=INK2); lx += 34
plt.savefig("figs/fig1_workflow_v4.png", bbox_inches="tight", facecolor="white"); print("ok")
