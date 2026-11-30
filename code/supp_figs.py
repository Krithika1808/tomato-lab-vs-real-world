import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300})
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f6", "#6fa3e6", "#2a78d6", "#123f78"])
ab = ["BS", "EB", "LB", "LM", "SLS", "TSM", "TS", "YLCV", "MV", "H"]
def cm_plot(ax, m, title):
    m = np.array(m, float); rs = m.sum(1, keepdims=True); mn = np.divide(m, rs, out=np.zeros_like(m), where=rs > 0)
    ax.imshow(mn, cmap=cmap, vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if rs[i, 0] > 0 and m[i, j] > 0: ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=5.6, color="white" if mn[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xticklabels(ab, fontsize=6.3, rotation=90); ax.set_yticklabels(ab, fontsize=6.3)
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("Actual", fontsize=8); ax.set_title(title, loc="left", fontsize=8.5)
    for s in ax.spines.values(): s.set_visible(False)
cf = json.load(open("results/confusion.json"))
fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.2))
for ax, (k, n), L in zip(axes.flat, [("mobilenetv2", "MobileNetV2"), ("efficientnetlite4", "EfficientNet-Lite4"), ("densenet121", "DenseNet-121"), ("resnet50v2", "ResNet-50 v2")], "ABCD"):
    cm_plot(ax, cf["conf"][k]["field"], f"({L}) {n}, real-world test (n = 746)")
plt.tight_layout(); plt.savefig("figs/figS1_field_confusion_all.png", bbox_inches="tight"); plt.close()
b = json.load(open("results/bias_extra.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
cm_plot(axes[0], b["cm"], "(A) Eight-pixel classifier (n = 3632)")
ax = axes[1]
# null distribution summarized from the stored values
ax.axvline(100 * b["perm_null_mean"], color="#8a8984", lw=1.2, ls="--", label=f"Permuted labels, mean ({100*b['perm_null_mean']:.1f}%)")
ax.axvspan(100 * b["perm_null_mean"] - 0.8, 100 * b["perm_null_max"], color="#d9d8d3", alpha=0.7, label=f"Permuted labels, range up to max ({100*b['perm_null_max']:.1f}%)")
ax.axvline(100 * b["split1_acc"], color="#eb6834", lw=2, label=f"Observed, eight pixels ({100*b['split1_acc']:.1f}%)")
ax.axvline(100 * b["corners_only_acc"], color="#2a78d6", lw=2, label=f"Observed, four corners ({100*b['corners_only_acc']:.1f}%)")
ax.axvline(10, color="#52514e", lw=1, ls=":", label="Random guessing (10%)")
ax.set_xlim(0, 70); ax.set_yticks([]); ax.set_xlabel("Laboratory test accuracy (%)"); ax.set_title("(B) Permutation test (99 runs)", loc="left", fontsize=8.5)
ax.legend(fontsize=6.4, frameon=False, loc="upper left"); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
plt.tight_layout(); plt.savefig("figs/figS2_background_rf.png", bbox_inches="tight"); plt.close()
