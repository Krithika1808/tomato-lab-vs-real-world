"""Sensitivity of real-world results to PlantDoc duplicates and label conflicts; fold-wise adaptation statistics."""
import json, itertools, numpy as np, pandas as pd
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score
NAMES = {"mobilenetv2": "MobileNetV2", "efficientnetlite4": "EfficientNet-Lite4", "densenet121": "DenseNet-121", "resnet50v2": "ResNet-50 v2"}
b = np.load("feats/densenet121_plantdoc.npz"); F = b["X"] / np.linalg.norm(b["X"], axis=1, keepdims=True); yf = b["y"]
S = F @ F.T; pairs = [(i, j) for i, j in zip(*np.triu_indices(len(F), 1)) if S[i, j] >= 0.95]
conf = [(i, j) for i, j in pairs if yf[i] != yf[j]]; same = [(i, j) for i, j in pairs if yf[i] == yf[j]]
drop = set(i for p in conf for i in p) | set(j for i, j in same)
keep = np.array([i not in drop for i in range(len(yf))])
cls_pairs = pd.Series([f"{yf[i]} / {yf[j]}" for i, j in conf]).value_counts().to_dict()
rows = []
for k, n in NAMES.items():
    a = np.load(f"feats/{k}_plantvillage.npz"); bb = np.load(f"feats/{k}_plantdoc.npz"); X, y, Xf = a["X"], a["y"], bb["X"]
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(X, y))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, tol=1e-3, class_weight="balanced")).fit(X[tr], y[tr])
    pf = m.predict(Xf); rows.append(dict(model=n, acc_all=accuracy_score(yf, pf), acc_dedup=accuracy_score(yf[keep], pf[keep]), n_dedup=int(keep.sum())))
sens = pd.DataFrame(rows); print(sens.round(4).to_string())
af = pd.read_csv("results/adaptation_folds.csv"); stats = []
for n in NAMES.values():
    d = af[af.model == n]; g = lambda mode, k: d[(d["mode"] == mode) & (d.k == k)].sort_values("fold").acc.values
    z, t10, al, fo = g("PV+field", "0"), g("PV+field", "10"), g("PV+field", "all"), g("Field only", "all")
    for lab, u, v in (("0 vs 10", z, t10), ("10 vs all", t10, al), ("all: combined vs field only", al, fo)):
        tt = ttest_rel(v, u); stats.append(dict(model=n, comparison=lab, mean_a=u.mean(), mean_b=v.mean(), diff=(v - u).mean(), folds_improved=int((v > u).sum()), t=tt.statistic, p=tt.pvalue))
st = pd.DataFrame(stats); st.to_csv("results/adaptation_tests.csv", index=False); print(st.round(4).to_string())
print(af.pivot_table(index=["model", "mode", "k"], columns="fold", values="acc").round(3).to_string())
json.dump(dict(near_pairs=len(pairs), conflict_pairs=len(conf), same_label_pairs=len(same), dropped=len(drop), conflict_classes=cls_pairs,
               sens=rows), open("results/plantdoc_sensitivity.json", "w"), indent=1, default=float)
print(len(pairs), len(conf), len(same), len(drop), cls_pairs)
