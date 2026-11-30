"""Re-run of the adaptation experiment (identical protocol to analyse.py) that keeps fold-wise values for paired tests."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
NAMES = {"mobilenetv2": "MobileNetV2", "efficientnetlite4": "EfficientNet-Lite4", "densenet121": "DenseNet-121", "resnet50v2": "ResNet-50 v2"}
head = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, tol=1e-3, class_weight="balanced"))
mf1 = lambda y, p: f1_score(y, p, average="macro", labels=sorted(set(y)), zero_division=0)
rows = []
for key, nm in NAMES.items():
    a = np.load(f"feats/{key}_plantvillage.npz"); b = np.load(f"feats/{key}_plantdoc.npz"); X, y, Xf, yf = a["X"], a["y"], b["X"], b["y"]
    keep = yf != "Two-spotted spider mite"; Xk, yk = Xf[keep], yf[keep]
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(Xk, yk)):
        for k, mode in [(0, "PV+field"), (10, "PV+field"), ("all", "PV+field"), ("all", "Field only")]:
            rng = np.random.default_rng(100 + fold)
            sel = tr if k == "all" else (np.concatenate([rng.choice(tr[yk[tr] == c], min(k, (yk[tr] == c).sum()), replace=False) for c in np.unique(yk)]) if k > 0 else np.array([], int))
            m = head()
            if mode == "Field only": m.fit(Xk[sel], yk[sel])
            else:
                sub = np.random.default_rng(fold).choice(len(X), 4000, replace=False)
                m.fit(np.vstack([X[sub], Xk[sel]]), np.concatenate([y[sub], yk[sel]]), logisticregression__sample_weight=np.concatenate([np.ones(len(sub)), np.full(len(sel), 10.0)]))
            p = m.predict(Xk[te]); rows.append(dict(model=nm, mode=mode, k=str(k), fold=fold, acc=accuracy_score(yk[te], p), f1=mf1(yk[te], p), n_test=len(te)))
            print(nm, mode, k, fold, round(rows[-1]["acc"], 4), flush=True)
pd.DataFrame(rows).to_csv("results/adaptation_folds.csv", index=False)
