import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
b = np.load("feats/densenet121_plantdoc.npz"); F = b["X"] / np.linalg.norm(b["X"], axis=1, keepdims=True); yf = b["y"]
S = F @ F.T; pairs = [(i, j) for i, j in zip(*np.triu_indices(len(F), 1)) if S[i, j] >= 0.95]
drop = set(i for i, j in pairs if yf[i] != yf[j]) | set(j for i, j in pairs)
a = np.load("feats/densenet121_plantvillage.npz"); X, y = a["X"], a["y"]
keep = np.array([(i not in drop) and yf[i] != "Two-spotted spider mite" for i in range(len(yf))]); Xk, yk = b["X"][keep], yf[keep]
head = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, tol=1e-3, class_weight="balanced"))
res = {}
for k in [0, 10, "all"]:
    acc = []
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(Xk, yk)):
        rng = np.random.default_rng(100 + fold)
        sel = tr if k == "all" else (np.concatenate([rng.choice(tr[yk[tr] == c], min(k, (yk[tr] == c).sum()), replace=False) for c in np.unique(yk)]) if k else np.array([], int))
        sub = np.random.default_rng(fold).choice(len(X), 4000, replace=False)
        m = head().fit(np.vstack([X[sub], Xk[sel]]), np.concatenate([y[sub], yk[sel]]), logisticregression__sample_weight=np.concatenate([np.ones(4000), np.full(len(sel), 10.0)]))
        acc.append(accuracy_score(yk[te], m.predict(Xk[te])))
    res[str(k)] = (np.mean(acc), np.std(acc, ddof=1) / np.sqrt(5))
print(len(yk), res)
pd.DataFrame(res, index=["mean", "se"]).to_csv("results/adaptation_dedup_densenet.csv")
