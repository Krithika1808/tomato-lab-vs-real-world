"""Field-test point estimates and bootstrap 95% CIs (2000 resamples of the 746 PlantDoc images) for the classifier
trained on the first PlantVillage split (seed 42) of each network; laboratory values for the same split."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
KEYS = {"mobilenetv2": "MobileNetV2", "efficientnetlite4": "EfficientNet-Lite4", "densenet121": "DenseNet-121", "resnet50v2": "ResNet-50 v2"}
def ci(y, p, fn):
    rng = np.random.default_rng(42); v = [fn(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)
mf1 = lambda y, p: f1_score(y, p, average="macro", labels=sorted(set(y)), zero_division=0)
rows = []
for k, n in KEYS.items():
    a = np.load(f"feats/{k}_plantvillage.npz"); b = np.load(f"feats/{k}_plantdoc.npz"); X, y, Xf, yf = a["X"], a["y"], b["X"], b["y"]
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(X, y))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, tol=1e-3, class_weight="balanced")).fit(X[tr], y[tr])
    p = m.predict(X[te]); pf = m.predict(Xf); pr = m.predict_proba(Xf)
    la, fa = accuracy_score(y[te], p), accuracy_score(yf, pf)
    rows.append(dict(model=n, lab_acc=la, lab_acc_lo=ci(y[te], p, accuracy_score)[0], lab_acc_hi=ci(y[te], p, accuracy_score)[1], lab_f1=mf1(y[te], p),
                     field_acc=fa, field_acc_lo=ci(yf, pf, accuracy_score)[0], field_acc_hi=ci(yf, pf, accuracy_score)[1],
                     field_f1=mf1(yf, pf), field_f1_lo=ci(yf, pf, mf1)[0], field_f1_hi=ci(yf, pf, mf1)[1],
                     field_top3=top_k_accuracy_score(yf, pr, k=3, labels=m.classes_), drop_pts=100 * (la - fa)))
r = pd.DataFrame(rows); r.to_csv("results/split1_lab_field_ci.csv", index=False); print(r.round(4).to_string())
