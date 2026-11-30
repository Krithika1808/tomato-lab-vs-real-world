"""Capture-bias check (after Noyan 2022): classify PlantVillage tomato images using only 8 background pixels
(the four corners and four edge mid-points), with a random forest and the same repeated 80/20 splits."""
import glob, json, numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
import sys; sys.path.insert(0, "/home/claude/tomato"); from extract import PV, ROOT
X, y = [], []
for d, lab in PV.items():
    for p in sorted(glob.glob(f"{ROOT}/pv/raw/color/{d}/*")):
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32); h, w, _ = a.shape
        pts = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (0, w // 2), (h - 1, w // 2), (h // 2, 0), (h // 2, w - 1)]
        X.append(np.concatenate([a[r, c] for r, c in pts])); y.append(lab)
X, y = np.array(X), np.array(y); accs = []
for r in range(5):
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42 + r).split(X, y))
    m = RandomForestClassifier(300, random_state=42, n_jobs=2).fit(X[tr], y[tr]); accs.append(accuracy_score(y[te], m.predict(X[te])))
maj = max(np.mean(y == c) for c in np.unique(y))
res = dict(acc_mean=float(np.mean(accs)), acc_se=float(np.std(accs, ddof=1) / np.sqrt(5)), majority_class_rate=float(maj), chance=1 / 10, n=len(y))
json.dump(res, open(f"{ROOT}/results/bias_check.json", "w"), indent=1); print(res)
