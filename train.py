import argparse, os
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import cvd

def models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42),
        "MLP": MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, max_iter=300, random_state=42),
    }

def save(name, out):
    plt.tight_layout()
    plt.savefig(f"{out}/{name}.png", dpi=150)
    plt.close()

def main(data, second=None, mapping=None, out="artifacts"):
    os.makedirs(out, exist_ok=True)
    d = cvd.load_primary(data)
    if second:
        d = cvd.integrate(d, cvd.load_second(second, mapping))
    d = cvd.clean(d)
    cols = [c for c in cvd.CLINICAL + cvd.LIFESTYLE if c in d]
    Xtr, Xte, ytr, yte = train_test_split(d[cols], d[cvd.TARGET].astype(int), test_size=0.2,
                                          stratify=d[cvd.TARGET], random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    _, ax = plt.subplots(figsize=(7, 6))
    for name, model in models().items():
        pipe = cvd.build(model, cols)
        cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
        fitted[name] = pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        yhat = (p >= 0.5).astype(int)
        rows.append({"model": name, "cv_auc": cv_auc, "accuracy": accuracy_score(yte, yhat),
                     "precision": precision_score(yte, yhat), "recall": recall_score(yte, yhat),
                     "f1": f1_score(yte, yhat), "auc": roc_auc_score(yte, p)})
        RocCurveDisplay.from_predictions(yte, p, name=name, ax=ax)
    save("roc_curves", out)
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(f"{out}/metrics.csv")
    print(table.round(4))
    best = table.cv_auc.idxmax()  # chosen by cross-validation, not by the test set
    pipe = fitted[best]
    print("Best model:", best)

    ConfusionMatrixDisplay.from_estimator(pipe, Xte, yte)
    plt.title(best)
    save("confusion_matrix", out)
    table.drop(columns="cv_auc").plot.bar(figsize=(10, 5), ylim=(0, 1))
    plt.legend(loc="lower right")
    save("model_comparison", out)
    imp = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=42)
    pd.Series(imp.importances_mean, index=cols).sort_values().plot.barh()
    plt.xlabel("Drop in AUC when shuffled")
    save("feature_importance", out)

    groups = {"Clinical": [c for c in cols if c in cvd.CLINICAL],
              "Lifestyle": [c for c in cols if c in cvd.LIFESTYLE], "Combined": cols}
    scores = {}
    for name, g in groups.items():
        if g:
            m = cvd.build(models()[best], g).fit(Xtr[g], ytr)
            scores[name] = roc_auc_score(yte, m.predict_proba(Xte[g])[:, 1])
    pd.Series(scores).to_csv(f"{out}/feature_groups.csv", header=["auc"])
    pd.Series(scores).plot.bar(ylim=(0.5, 1), rot=0)
    plt.ylabel("Test AUC")
    save("feature_groups", out)

    typical = {c: float(Xtr[c].mode()[0] if c in cvd.BINARY + ["cholesterol", "gluc"] else Xtr[c].median()) for c in cols}
    for name, p in fitted.items():
        joblib.dump(p, f"{out}/{name.lower().replace(' ', '_')}.joblib")
    joblib.dump({"pipeline": pipe, "columns": cols, "typical": typical, "name": best}, f"{out}/model.joblib")

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--second")
    a.add_argument("--mapping")
    args = a.parse_args()
    main(args.data, args.second, args.mapping)
