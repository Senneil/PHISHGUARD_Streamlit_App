"""
PHISHGUARD - train and export the models used by the Streamlit app.

Reproduces the notebook pipeline exactly:
  drop Index -> convert class (1 = phishing) -> drop duplicates -> stratified 80/20 split
  -> Model D (grid search best: 300 trees, LR 0.1, depth 5)
  -> Model E (D settings + HTTPS augmentation on training data only)

Run:  python train_model.py            (needs phishing.csv in the same folder)
Out:  model.joblib  (both models + test metrics + feature importance)
"""
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
BEST_PARAMS = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 5, "subsample": 1.0}
AUG_FRACTION = 0.5
TARGET_RECALL = 0.97      # "Suspicious" threshold: lowest risk that still catches 97% of phishing (CV)

def evaluate(m, X_eval, y_eval):
    p = m.predict(X_eval)
    pr = m.predict_proba(X_eval)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_eval, p).ravel()
    return {"Accuracy": accuracy_score(y_eval, p), "Precision": precision_score(y_eval, p),
            "Recall": recall_score(y_eval, p), "F1": f1_score(y_eval, p),
            "AUC": roc_auc_score(y_eval, pr),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def augment(X_tr, y_tr):
    """Copies of phishing rows (HTTPS != 1) with HTTPS set to 1 - training data only."""
    cand = X_tr[(y_tr == 1) & (X_tr["HTTPS"] != 1)]
    rows = cand.sample(frac=AUG_FRACTION, random_state=SEED).copy()
    rows["HTTPS"] = 1
    return (pd.concat([X_tr, rows], ignore_index=True),
            pd.concat([y_tr, pd.Series(1, index=rows.index)], ignore_index=True), len(rows))


def recall_threshold(X_tr, y_tr, use_aug):
    """5-fold CV on the TRAINING data only: out-of-fold phishing probabilities, then the
    highest threshold whose recall is at least TARGET_RECALL. The test set is not used."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = pd.Series(0.0, index=X_tr.index)
    for tr, va in cv.split(X_tr, y_tr):
        Xf, yf = X_tr.iloc[tr], y_tr.iloc[tr]
        if use_aug:
            Xf, yf, _ = augment(Xf, yf)
        m = GradientBoostingClassifier(**BEST_PARAMS, random_state=SEED).fit(Xf, yf)
        oof.iloc[va] = m.predict_proba(X_tr.iloc[va])[:, 1]
    for t in [x / 100 for x in range(50, 4, -1)]:
        if recall_score(y_tr, oof >= t) >= TARGET_RECALL:
            return t
    return 0.05


def evaluate_at(m, X_eval, y_eval, t):
    p = (m.predict_proba(X_eval)[:, 1] >= t).astype(int)
    return {"Threshold": t, "Recall": recall_score(y_eval, p), "Precision": precision_score(y_eval, p),
            "Accuracy": accuracy_score(y_eval, p), "FN": int(((p == 0) & (y_eval == 1)).sum()),
            "FP": int(((p == 1) & (y_eval == 0)).sum())}


def train(csv_path="phishing.csv", verbose=True):
    """Run the notebook pipeline and return the model bundle."""
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Index", "id"], errors="ignore")
    TARGET = df.columns[-1]
    df[TARGET] = (df[TARGET] == -1).astype(int)          # 1 = phishing, 0 = legitimate
    if verbose: print("Loaded:", df.shape)
    df = df.dropna().drop_duplicates()
    if verbose: print("After removing duplicates:", len(df))

    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    if verbose: print("Train:", len(X_train), " Test:", len(X_test))


    # ---- Model D: grid search best ----
    model_d = GradientBoostingClassifier(**BEST_PARAMS, random_state=SEED)
    model_d.fit(X_train, y_train)

    # ---- Model E: HTTPS augmentation (training data only) ----
    X_train_aug, y_train_aug, n_aug = augment(X_train, y_train)
    model_e = GradientBoostingClassifier(**BEST_PARAMS, random_state=SEED)
    model_e.fit(X_train_aug, y_train_aug)
    if verbose: print("Augmented rows added:", n_aug)

    # ---- Stress test: every phishing site in the test set gets HTTPS = 1 ----
    X_test_https = X_test.copy()
    X_test_https.loc[y_test == 1, "HTTPS"] = 1

    metrics = {
        "D": {"normal": evaluate(model_d, X_test, y_test), "stress": evaluate(model_d, X_test_https, y_test)},
        "E": {"normal": evaluate(model_e, X_test, y_test), "stress": evaluate(model_e, X_test_https, y_test)},
    }
    for k, v in metrics.items():
        for t, r in v.items():
            if verbose: print(k, t, {m: round(s, 3) for m, s in r.items()})

    thresholds = {"D": recall_threshold(X_train, y_train, False),
                  "E": recall_threshold(X_train, y_train, True)}
    for k, m in [("D", model_d), ("E", model_e)]:
        metrics[k]["threshold"] = evaluate_at(m, X_test, y_test, thresholds[k])
        if verbose: print(k, "suspicious threshold", {a: round(b, 3) for a, b in metrics[k]["threshold"].items()})

    bundle = {
        "thresholds": thresholds,
        "columns": list(X.columns),
        "models": {
            "D": {"name": "Model D - Grid search best", "model": model_d,
                  "importance": dict(zip(X.columns, model_d.feature_importances_))},
            "E": {"name": "Model E - HTTPS-augmented", "model": model_e,
                  "importance": dict(zip(X.columns, model_e.feature_importances_))},
        },
        "metrics": metrics,
        "params": BEST_PARAMS,
        "info": {"rows_raw": 11054, "rows_clean": len(df), "train": len(X_train), "test": len(X_test),
                 "aug_rows": n_aug},
    }
    return bundle


if __name__ == "__main__":
    joblib.dump(train(), "model.joblib", compress=3)
    print("Saved model.joblib")
