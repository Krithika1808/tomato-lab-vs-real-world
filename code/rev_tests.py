"""Revision analyses: McNemar tests (split-1 classifiers), field prediction distribution, duplicate check, image sizes."""
import json, hashlib, itertools, numpy as np, pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
NAMES = {"mobilenetv2": "MobileNetV2", "efficientnetlite4": "EfficientNet-Lite4", "densenet121": "DenseNet-121", "resnet50v2": "ResNet-50 v2"}
out = {}; corr_f = {}; corr_l = {}; predf = {}
for k, n in NAMES.items():
    a = np.load(f"feats/{k}_plantvillage.npz"); b = np.load(f"feats/{k}_plantdoc.npz"); X, y, Xf, yf = a["X"], a["y"], b["X"], b["y"]
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(X, y))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, tol=1e-3, class_weight="balanced")).fit(X[tr], y[tr])
    p = m.predict(X[te]); pf = m.predict(Xf)
    corr_l[n] = p == y[te]; corr_f[n] = pf == yf; predf[n] = pf
    print(n, accuracy_score(y[te], p), accuracy_score(yf, pf), flush=True)
def mcn(a, b):
    b01 = int(np.sum(a & ~b)); b10 = int(np.sum(~a & b)); return b01, b10, binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
rows = []
for dom, C in (("Laboratory", corr_l), ("Real-world", corr_f)):
    res = []
    for x, z in itertools.combinations(NAMES.values(), 2):
        b01, b10, pv = mcn(C[x], C[z]); res.append(dict(domain=dom, net_a=x, net_b=z, acc_a=C[x].mean(), acc_b=C[z].mean(), a_only=b01, b_only=b10, p=pv))
    ps = np.array([r["p"] for r in res]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(order): run = max(run, min(1, ps[j] * (len(ps) - i))); adj[j] = run
    for r, q in zip(res, adj): r["p_holm"] = q
    rows += res
mc = pd.DataFrame(rows); mc.to_csv("results/mcnemar.csv", index=False); print(mc.round(4).to_string())
# field prediction distribution vs true distribution
yf = np.load("feats/densenet121_plantdoc.npz")["y"]; yp = np.load("feats/densenet121_plantvillage.npz")["y"]
dist = pd.DataFrame({n: pd.Series(v).value_counts(normalize=True) for n, v in predf.items()}).fillna(0)
dist["PlantDoc true"] = pd.Series(yf).value_counts(normalize=True); dist["PlantVillage train share"] = pd.Series(yp).value_counts(normalize=True)
dist.to_csv("results/field_pred_distribution.csv"); print((dist * 100).round(1).to_string())
# duplicates: exact (md5) and near (DenseNet cosine >= 0.95) within PlantDoc
b = np.load("feats/densenet121_plantdoc.npz"); paths = b["path"]; F = b["X"] / np.linalg.norm(b["X"], axis=1, keepdims=True)
md5 = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in paths]
exact = len(md5) - len(set(md5))
S = F @ F.T; iu = np.triu_indices(len(F), 1); sims = S[iu]
near = [(paths[i], paths[j], float(S[i, j]), b["y"][i], b["y"][j]) for i, j in zip(*iu) if S[i, j] >= 0.95]
sizes = np.array([Image.open(p).size for p in paths]); short = sizes.min(1)
# cross-domain: max similarity of each PlantDoc image to PlantVillage
a = np.load("feats/densenet121_plantvillage.npz"); G = a["X"] / np.linalg.norm(a["X"], axis=1, keepdims=True)
cross = (F @ G.T).max(1)
out = dict(n=len(paths), exact_dup=exact, near_dup_pairs=len(near), near_dup_label_conflict=sum(1 for t in near if t[3] != t[4]),
           near_examples=near[:20], short_side_min=int(short.min()), short_side_median=float(np.median(short)), short_lt_100=int((short < 100).sum()),
           cross_max_sim_max=float(cross.max()), cross_ge_095=int((cross >= 0.95).sum()), sim_p99=float(np.percentile(sims, 99)))
json.dump(out, open("results/plantdoc_quality.json", "w"), indent=1, default=str); print({k: v for k, v in out.items() if k != "near_examples"}); print(near[:10])
