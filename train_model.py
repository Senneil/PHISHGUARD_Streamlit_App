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
from sklearn.model_selection import train_test_split

SEED = 42
BEST_PARAMS = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 5, "subsample": 1.0}
AUG_FRACTION = 0.5

def evaluate(m, X_eval, y_eval):
    p = m.predict(X_eval)
    pr = m.predict_proba(X_eval)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_eval, p).ravel()
    return {"Accuracy": accuracy_score(y_eval, p), "Precision": precision_score(y_eval, p),
            "Recall": recall_score(y_eval, p), "F1": f1_score(y_eval, p),
            "AUC": roc_auc_score(y_eval, pr),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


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
    candidates = X_train[(y_train == 1) & (X_train["HTTPS"] != 1)]
    aug_rows = candidates.sample(frac=AUG_FRACTION, random_state=SEED).copy()
    aug_rows["HTTPS"] = 1
    X_train_aug = pd.concat([X_train, aug_rows], ignore_index=True)
    y_train_aug = pd.concat([y_train, pd.Series(1, index=aug_rows.index)], ignore_index=True)
    model_e = GradientBoostingClassifier(**BEST_PARAMS, random_state=SEED)
    model_e.fit(X_train_aug, y_train_aug)
    if verbose: print("Augmented rows added:", len(aug_rows))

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

    bundle = {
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
                 "aug_rows": len(aug_rows)},
    }
    return bundle


if __name__ == "__main__":
    joblib.dump(train(), "model.joblib", compress=3)
    print("Saved model.joblib")
