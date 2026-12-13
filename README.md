# PHISHGUARD – Streamlit App

Gradient Boosting phishing website detector (CST 9/L – Machine Learning, University of Mindanao).

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (URL check, manual features, model info) |
| `url_to_features.py` | Converts a URL into the 30 dataset features (-1 / 0 / 1), following redirects and short links |
| `modern_checks.py` | Extra rule-based checks for modern phishing (brand names in fake domains, free hosting, abused domain endings, look-alike letters, fake login forms) |
| `train_model.py` | Same pipeline as the notebook; trains Model D and Model E and saves `model.joblib` |
| `model.joblib` | Trained models + test metrics + feature importance |
| `phishing.csv` | Kaggle dataset (used for retraining and the "random record" buttons) |
| `requirements.txt` | Python packages |



## Results reproduced from the notebook
| Model | Accuracy | F1 | Recall | ROC-AUC |
|---|---|---|---|---|
| D – Grid search best (300 trees, LR 0.1, depth 5) | 0.954 | 0.955 | 0.947 | 0.994 |
| E – HTTPS-augmented | 0.956 | 0.957 | 0.959 | 0.994 |

## Risk levels
- **Dangerous:** model risk ≥ 80%, or a strong red flag from the extra modern checks
- **Suspicious:** model risk at or above the recall threshold (0.37 for Model E, 0.24 for Model D), or one weaker red flag
- **Looks safe:** everything else

The recall threshold is chosen by 5-fold cross-validation on the training data only, as the highest
threshold that still catches at least 97% of phishing sites. Model E (HTTPS-augmented) is the default,
because most phishing sites today use HTTPS.
