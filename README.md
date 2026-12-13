# PHISHGUARD – Streamlit App

Gradient Boosting phishing website detector (CST 9/L – Machine Learning, University of Mindanao).

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (URL check, manual features, model info) |
| `url_to_features.py` | Converts a URL into the 30 dataset features (-1 / 0 / 1) |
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
Dangerous ≥ 80% · Suspicious 50–79% · Looks safe < 50%
