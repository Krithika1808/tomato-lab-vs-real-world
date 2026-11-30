"""Lab (PlantVillage) and lab-to-field (PlantDoc) evaluation of frozen ImageNet backbones + logistic-regression heads.
Outputs results/*.csv|json. Seeds fixed (42 + repeat index)."""
import json, os, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support, top_k_accuracy_score

ROOT = "/home/claude/tomato"; OUT = f"{ROOT}/results/"; os.makedirs(OUT, exist_ok=True)
KEYS = ["mobilenetv2", "efficientnetlite4", "densenet121", "resnet50v2"]
NAMES = {"mobilenetv2": "MobileNetV2", "efficientnetlite4": "EfficientNet-Lite4", "densenet121": "DenseNet-121", "resnet50v2": "ResNet-50 v2"}
CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mould", "Septoria leaf spot", "Two-spotted spider mite", "Target spot",
           "Yellow leaf curl virus", "Mosaic virus", "Healthy"]
REPEATS, B = 5, 2000
rng0 = np.random.default_rng(42)


def head(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500, tol=1e-3, class_weight="balanced"))


def tune(X, y, seed):
    gs = GridSearchCV(head(1.0), {"logisticregression__C": [0.01, 0.1, 1.0]}, scoring="f1_macro",
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=1)
    gs.fit(X, y); return gs.best_params_["logisticregression__C"], gs.best_score_


def boot_ci(y, p, fn):
    rng = np.random.default_rng(42); n = len(y); v = []
    for _ in range(B):
        i = rng.integers(0, n, n); v.append(fn(y[i], p[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


mf1 = lambda y, p: f1_score(y, p, average="macro", labels=sorted(set(y)), zero_division=0)
lab_rows, field_rows, conf, perclass, adapt_rows, timing = [], [], {}, [], [], {}
for key in KEYS:
    pv = np.load(f"{ROOT}/feats/{key}_plantvillage.npz"); pd_ = np.load(f"{ROOT}/feats/{key}_plantdoc.npz")
    X, y = pv["X"], pv["y"]; Xf, yf = pd_["X"], pd_["y"]
    accs, f1s, fa, ff, ft3 = [], [], [], [], []
    for r in range(REPEATS):
        sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=42 + r); tr, te = next(sss.split(X, y))
        t = time.time()
        if r == 0: C, cvf1 = tune(X[tr], y[tr], 42 + r)
        m = head(C).fit(X[tr], y[tr]); fit_s = time.time() - t
        p = m.predict(X[te]); accs.append(accuracy_score(y[te], p)); f1s.append(mf1(y[te], p))
        pf = m.predict(Xf); fa.append(accuracy_score(yf, pf)); ff.append(mf1(yf, pf))
        proba = m.predict_proba(Xf); ft3.append(top_k_accuracy_score(yf, proba, k=3, labels=m.classes_))
        if r == 0:
            lab_ci = (boot_ci(y[te], p, accuracy_score), boot_ci(y[te], p, mf1)); field_ci = (boot_ci(yf, pf, accuracy_score), boot_ci(yf, pf, mf1))
            conf[key] = dict(lab=confusion_matrix(y[te], p, labels=CLASSES).tolist(), field=confusion_matrix(yf, pf, labels=CLASSES).tolist(), C=C, cv_f1=cvf1)
            pl = precision_recall_fscore_support(y[te], p, labels=CLASSES, zero_division=0); pfc = precision_recall_fscore_support(yf, pf, labels=CLASSES, zero_division=0)
            for i, c in enumerate(CLASSES):
                perclass.append(dict(model=NAMES[key], cls=c, lab_n=int(pl[3][i]), lab_precision=pl[0][i], lab_recall=pl[1][i], lab_f1=pl[2][i],
                                     field_n=int(pfc[3][i]), field_precision=pfc[0][i], field_recall=pfc[1][i], field_f1=pfc[2][i]))
            timing[key] = dict(fit_seconds=fit_s, C=C)
        print(key, r, C, round(accs[-1], 4), round(fa[-1], 4), flush=True)
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
    lab_rows.append(dict(model=NAMES[key], dim=X.shape[1], acc_mean=np.mean(accs), acc_se=se(accs), f1_mean=np.mean(f1s), f1_se=se(f1s),
                         acc_ci_lo=lab_ci[0][0], acc_ci_hi=lab_ci[0][1], f1_ci_lo=lab_ci[1][0], f1_ci_hi=lab_ci[1][1]))
    field_rows.append(dict(model=NAMES[key], acc_mean=np.mean(fa), acc_se=se(fa), f1_mean=np.mean(ff), f1_se=se(ff), top3_mean=np.mean(ft3), top3_se=se(ft3),
                           acc_ci_lo=field_ci[0][0], acc_ci_hi=field_ci[0][1], f1_ci_lo=field_ci[1][0], f1_ci_hi=field_ci[1][1]))
    # field adaptation: 5-fold stratified CV over PlantDoc (8 classes with >= 40 images); add k field images per class to PV training
    keep = yf != "Two-spotted spider mite"; Xk, yk = Xf[keep], yf[keep]
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for k in [0, 10, "all"]:
        for mode in ["PlantVillage + field", "Field only"]:
            if mode == "Field only" and k != "all": continue
            acc_k, f1_k = [], []
            for fold, (tr, te) in enumerate(skf.split(Xk, yk)):
                rng = np.random.default_rng(100 + fold)
                if k == "all": sel = tr
                else: sel = np.concatenate([rng.choice(tr[yk[tr] == c], min(k, (yk[tr] == c).sum()), replace=False) for c in np.unique(yk)]) if k > 0 else np.array([], int)
                if mode == "Field only":
                    Xtr, ytr, w = Xk[sel], yk[sel], None
                else:
                    sub = np.random.default_rng(fold).choice(len(X), 4000, replace=False)  # PV subsample to keep fits tractable
                    Xtr = np.vstack([X[sub], Xk[sel]]); ytr = np.concatenate([y[sub], yk[sel]])
                    w = np.concatenate([np.ones(len(sub)), np.full(len(sel), 10.0)])  # up-weight field images
                m = head(timing[key]["C"])
                m.fit(Xtr, ytr, logisticregression__sample_weight=w) if w is not None else m.fit(Xtr, ytr)
                p = m.predict(Xk[te]); acc_k.append(accuracy_score(yk[te], p)); f1_k.append(mf1(yk[te], p))
            adapt_rows.append(dict(model=NAMES[key], mode=mode, k=str(k), acc_mean=np.mean(acc_k), acc_se=se(acc_k), f1_mean=np.mean(f1_k), f1_se=se(f1_k)))
            print(key, mode, k, round(np.mean(acc_k), 3), flush=True)
pd.DataFrame(lab_rows).to_csv(OUT + "lab_performance.csv", index=False)
pd.DataFrame(field_rows).to_csv(OUT + "field_performance.csv", index=False)
pd.DataFrame(perclass).to_csv(OUT + "per_class.csv", index=False)
pd.DataFrame(adapt_rows).to_csv(OUT + "field_adaptation.csv", index=False)
json.dump(dict(conf=conf, timing=timing, classes=CLASSES), open(OUT + "confusion.json", "w"), indent=1)
print(pd.DataFrame(lab_rows).round(4).to_string()); print(pd.DataFrame(field_rows).round(4).to_string()); print(pd.DataFrame(adapt_rows).round(3).to_string())
