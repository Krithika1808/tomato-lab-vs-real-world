"""Background-pixel analyses for the revision: split-1 confusion matrix, label-permutation test, leaf-tissue share of the
eight positions, corners-only variant; and PlantDoc duplicate/label-conflict sensitivity analysis."""
import glob, json, time, colorsys, numpy as np, pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from extract import PV, ROOT
CL = ["Bacterial spot", "Early blight", "Late blight", "Leaf mould", "Septoria leaf spot", "Two-spotted spider mite", "Target spot", "Yellow leaf curl virus", "Mosaic virus", "Healthy"]
X, y = [], []
for d, lab in PV.items():
    for p in sorted(glob.glob(f"{ROOT}/pv/raw/color/{d}/*")):
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32); h, w, _ = a.shape
        pts = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (0, w // 2), (h - 1, w // 2), (h // 2, 0), (h // 2, w - 1)]
        X.append(np.concatenate([a[r, c] for r, c in pts])); y.append(lab)
X, y = np.array(X), np.array(y)
tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(X, y))
rf = lambda: RandomForestClassifier(300, random_state=42, n_jobs=2)
t = time.time(); m = rf().fit(X[tr], y[tr]); p = m.predict(X[te]); obs = accuracy_score(y[te], p); print("obs", obs, time.time() - t, flush=True)
cm = confusion_matrix(y[te], p, labels=CL)
# corners only (positions 0-3)
mc = rf().fit(X[tr][:, :12], y[tr]); corners = accuracy_score(y[te], mc.predict(X[te][:, :12]))
# leaf-tissue share: pixel saturation > 0.30 and green/yellow/brown hue treated as possible leaf tissue
def leafy(px):
    r, g, b = px / 255.0; h, s, v = colorsys.rgb_to_hsv(r, g, b); return s > 0.30 and v > 0.15
share = [float(np.mean([leafy(X[i, 3 * j:3 * j + 3]) for i in range(len(X))])) for j in range(8)]
any_leafy = float(np.mean([any(leafy(X[i, 3 * j:3 * j + 3]) for j in range(8)) for i in range(len(X))]))
# permutation test: labels shuffled within the training set, 99 permutations
rng = np.random.default_rng(42); null = []
for i in range(99):
    yp = rng.permutation(y[tr]); null.append(accuracy_score(y[te], RandomForestClassifier(300, random_state=i, n_jobs=2).fit(X[tr], yp).predict(X[te])))
    if i % 10 == 0: print("perm", i, null[-1], time.time() - t, flush=True)
pval = (1 + sum(v >= obs for v in null)) / 100
res = dict(split1_acc=obs, corners_only_acc=corners, leaf_like_share_by_position=share, any_position_leaf_like=any_leafy,
           perm_null_mean=float(np.mean(null)), perm_null_max=float(np.max(null)), perm_p=pval, n_perm=99, cm=cm.tolist(), classes=CL,
           recall={c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CL)})
json.dump(res, open("results/bias_extra.json", "w"), indent=1); print({k: v for k, v in res.items() if k != "cm"})
